# Spherical spectral model

The spherical spectral model classifies ligand intensity blobs using
rotation-invariant features computed from their point coordinates and
intensities.

## Pipeline

```text
sparse .npz blob
      |
      +------------------------------+
      |                              |
      v                              v
complete-input scalar stats     normalize coordinates
(computed before point limit)   clip intensities and pad to max_points
      |                              |
      v                              v
standardize with training       intensity / occupancy /
loader mean and std              squared-intensity channels
      |                              |
      v                              v
optional scalar branch          radial Gaussian shells
                                     |
                                     v
                                spherical harmonics
                                     |
                                     v
                                E3NN channel mixing
                                     |
                                     v
                         power spectrum + bispectrum
                         (+ intensity Gram if configured)
                                     |
                 +-------------------+
                 |
                 v
             concatenate features
                 |
                 v
        batch normalization + MLP
                 |
                 v
             ligand class
```

Each `.npz` sample provides point coordinates (`indices`) and intensity values
(`values`). With the default `data.max_points: 2000`, the data loader:

1. normalizes coordinates to be centered at the origin and fit within a unit
   sphere;
2. clips negative intensities to zero;
3. pads samples with zero-intensity points to 2,000 rows, rejecting samples
   larger than the configured maximum.

The model then computes spherical-harmonic coefficients in radial Gaussian
shells, mixes them with E3NN layers, and forms power-spectrum and bispectrum
features. When `gram: intensity` is selected, shell-pair Gram features from the
intensity channel are included. Optional global scalar features are appended
before the classifier.

## Package files

| File | Purpose |
| --- | --- |
| [`spherical_harmonics.py`](./spherical_harmonics.py) | Computes spherical-harmonic coefficients from point clouds. |
| [`encoder.py`](./encoder.py) | Mixes coefficients and computes invariant spectral features. |
| [`model.py`](./model.py) | Defines `SphericalSpectralModel`, its scalar branch, metrics, and optimizer. |

Data loading and point transforms are implemented in
[`src/pipeline/data_loader.py`](../../pipeline/data_loader.py). The nine global
scalar features are defined in
[`src/pipeline/global_statistics.py`](../../pipeline/global_statistics.py).
Training is orchestrated by [`src/scripts/train.py`](../../scripts/train.py).

## Model presets

The default preset is
[`configs/model/spectral_UP.yaml`](../../../configs/model/spectral_UP.yaml):

| Setting | Value |
| --- | --- |
| Epochs | 36 |
| Radial shells (`n_shells`) | 10 |
| Maximum harmonic degree (`lmax`) | 7 |
| Maximum radius (`r_max`) | 8.165355614309815 |
| Input channels (`n_channels`) | 3 |
| Mixed channels (`n_mix`) | 64 |
| Bispectrum degree (`bispec_lmax`) | 5 |
| Gram features (`gram`) | `none` |
| Global scalar branch | enabled, dimension 256 |
| Classifier widths | `[1024, 512, 256]` |

The other dataset presets are
[`spectral_TP.yaml`](../../../configs/model/spectral_TP.yaml) and
[`spectral_TU.yaml`](../../../configs/model/spectral_TU.yaml). These retain
their own dataset-specific model parameters; use the preset files as the
source of truth.

## Global scalar features

The scalar branch uses nine rotation-invariant statistics from the complete
input blob: point count, intensity totals, radius statistics, covariance
eigenvalues, and effective point count. These statistics are computed before
the point-cloud transform and point limit. During training, their mean and
standard deviation are fitted from the training loader and reused for
validation and test data.

The `use_globals` setting controls whether the model appends these features.
It is enabled in the UP, TP, and TU presets.

## Data layout and training

The default configuration expects:

```text
data/unthresholded_transform_probabilistic_2000pts/
├── train/<class>/*.npz
├── val/<class>/*.npz
└── test/<class>/*.npz
```

Train the default UP preset with:

```bash
uv run -m src.scripts.train
```

For TP or TU, select the matching model preset and dataset directory:

```bash
uv run -m src.scripts.train \
  model=spectral_TP \
  paths.data_dir=data/thresholded_transform_probabilistic_2000pts

uv run -m src.scripts.train \
  model=spectral_TU \
  paths.data_dir=data/thresholded_transform_uniform_2000pts
```

The default configuration combines training and validation data for training.
Checkpoints are saved under `checkpoints/`; the run directory is derived from
the model type and dataset.
