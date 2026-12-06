# Ligand Chemical Structure & 5-Point-Cloud Visualizer

Interactive 3D molecular and cryo-EM point-cloud visualization suite for inspecting **real experimental ligand chemical structures** alongside all **five point-cloud datasets** (and comparing model classification performance from `checkpoint_predictions/`).

Runs in your laptop's browser over SSH using a single multi-page Streamlit app:
- **🧬 Ligand & 5-Cloud Viewer** (`ligand_cloud_viewer.py`) — real PDB chemical structure + synchronized 5-view / single-view point clouds + optional **signed diverging XAI overlay** + clickable `min_val_loss` model prediction matrix with True-vs-Predicted popout + Presentation Mode
- **🔬 Class Explorer** (`class_explorer.py`) — canonical 2D/3D chemistry of any ligand class, Kabsch-aligned multi-instance 3D gallery of real cryo-EM blobs, and per-class `min_val_loss` accuracy/confusion explorer
- **🧠 XAI Explorer** (`xai_explorer.py`) — synchronized multi-panel 3D signed diverging XAI heatmaps (comparing 4 perturbation methods, multiple model architectures, TU/TP/UP datasets, or Predicted vs. True attributions on misclassified ligands), Deletion/Insertion logit-margin curves, diagnostic flags, and dataset-wide faithfulness benchmarks
- **⚙️ Transform Stack Playground** (`blob_visualization.py`) — existing interactive transform-stack experimenter

---

## Quick Start (Over SSH)

### 1. Start the app on the remote server

From the repository root (`/home/abielska/ligand-identification`):

```bash
uv run streamlit run src/visualizations/app.py \
  --server.headless true \
  --server.address 127.0.0.1 \
  --server.port 8501
```

> **Tip:** If port `8501` is already taken on the server, pick any free port (e.g. `--server.port 8505`) and use that same port in the SSH tunnel below.

### 2. Connect from your laptop

**Option A — Terminal SSH Port Forwarding (works on macOS, Linux, Windows PowerShell):**

Run this in a new terminal **on your laptop**:

```bash
ssh -N -L 8501:127.0.0.1:8501 <your_username>@<server_hostname>
```

Then open in your laptop browser:
👉 **http://localhost:8501**

**Option B — VS Code Remote-SSH:**
If you are connected to the server in VS Code Remote-SSH, VS Code automatically detects port `8501` when Streamlit starts. Open the **Ports** tab in the bottom panel and click the globe icon next to `8501` (or go to `http://localhost:8501`).

**Option C — Keep the app running after closing SSH (tmux/screen):**
```bash
tmux new -s viz
uv run streamlit run src/visualizations/app.py --server.headless true --server.address 127.0.0.1 --server.port 8501
# Detach with Ctrl+B, then D
```

---

## Datasets Indexed (All 66,557 Ligands)

All five datasets share the exact same 3D voxel grid per ligand (`0.2 Å / voxel`, CCP4/MRC `(z, y, x)` axis order) and 1-to-1 `<PDB_ID>_<CHAIN>_<RESSEQ>_<COMP_ID>.npz` filenames:

| Panel / Cloud | Default Directory | Override Environment Variable |
|---|---|---|
| **NoThreshold (Raw)** | `data/NoThresholdBlobs` | `LIGAND_VIZ_NO_THRESHOLD_DIR` |
| **Thresholded (Raw)** | `/home/ajurga/ligand-identification/data/cryoem_blobs` | `LIGAND_VIZ_THRESHOLDED_DIR` |
| **Thresholded Uniform (TU)** | `/home/ajurga/ligand-identification/data/thresholded_transform_uniform_2000pts` | `LIGAND_VIZ_TU_DIR` |
| **Thresholded Probabilistic (TP)** | `/home/ajurga/ligand-identification/data/thresholded_transform_probabilistic_2000pts` | `LIGAND_VIZ_TP_DIR` |
| **Unthresholded Probabilistic (UP)** | `/home/ajurga/ligand-identification/data/unthresholded_transform_probabilistic_2000pts` | `LIGAND_VIZ_UP_DIR` |

On first launch, the app scans all five folders (~2 s) and saves a local cache to `src/visualizations/.cache/` (gitignored) so subsequent starts take <0.2 s. You can rebuild the index anytime from **Sidebar → Dataset directories & cache → Rebuild dataset index**.

---

## Features & How to Use

### Real Chemical Structure & Automatic Alignment
- For every ligand `<PDB_ID>_<CHAIN>_<RESSEQ>_<COMP_ID>`, the app downloads the **real experimental 3D atomic coordinates (`_atom_site`) and exact covalent bond orders (`_chem_comp_bond`: single, double, triple, aromatic)** from RCSB PDB's ModelServer API (cached locally in `.cache/ligands/`).
- If an entry is unavailable or obsolete, it automatically falls back to the RCSB Chemical Component Dictionary (CCD) ideal geometry.
- **Zero manual alignment needed:** `.npz` voxel coordinates are converted from `(z, y, x)` to physical Ångström `(X, Y, Z)` at `0.2 Å/voxel`, centered on the ligand bounding box, and refined automatically via constrained 3D FFT cross-correlation (`±1.6 Å`) against `NoThresholdBlobs`. When thresholded files on disk suffer a PDB chain-case collision (e.g. `7X3U_z_601_ADP` storing chain `Z`), the app detects it automatically, warns you, and rigidly co-orients all 5 clouds via proper Kabsch rotation (`det(R)=+1`).
- **Chemistry representations:** `Ball & Stick` (default), `Sticks (Licorice)`, `Space-filling (VdW)`, and `Wireframe`, with standard CPK element coloring, selectable carbon color, optional atom labels, and hydrogen toggle.
- **Interactive Atom Hover (non-chemist friendly):** Hover over any atom in any panel to see its full element name, chemical symbol, atom ID, **atomic weight in Daltons (`Da` / `g/mol`)**, atomic number, bonded neighbors, and 3D Ångström coordinates — while highlighting that exact atom simultaneously across all 5 synchronized views.
- **Hover Help Everywhere:** Every header statistic, metadata field, CPK element chip, point-cloud table column, model-prediction column (`TU`, `TP`, `UP`, `Certainty`, `True Rank`, etc.), and sidebar control has a plain-English hover tooltip.

### Synchronized 5-View Grid & Single View
- **5-View Synchronized Grid:** Renders all five point clouds simultaneously inside a **single WebGL canvas** (2+3 grid with raw blobs on top and 2000-pt clouds on the bottom, or `1 × 5` horizontal strip). Rotating, zooming, or panning in **any** panel moves all five panels in frame-perfect lockstep.
- **Single View:** Full-width viewport where you switch the background between any of the 5 point clouds or **Chemical Structure Only**.
- **Point-cloud styles:**
  - `Points (Fast GPU)` — soft circular discs with optional **Density-weighted opacity** (keeps noisy low-density voxels in raw `NoThresholdBlobs` translucent so the chemical structure inside stays crisp)
  - `Lit Spheres` — instanced shaded 3D spheres
  - `Smoothed Isosurface` — ChimeraX-style nested Gaussian density shells (Marching Cubes)
- **Camera controls & High-Res PNG Export:** Use the top-right toolbar (`Iso`, `+X`, `+Y`, `+Z`, `Reset`, `PNG (HD)`) to snap views or download a publication-resolution PNG (single view or full 5-panel synchronized grid) on light or dark background.

### Search, Model Comparison (`min_val_loss` CSVs) & Presentation Mode
- **Search & Browse:** Filter across the **Evaluated Test Set (13,172 ligands)** or **All Ligands (66,557)** by filename/PDB substring, ligand 3-letter code, mapped class, folder split, or **Only ligands with XAI maps**, with `◀ Prev`, `🎲 Rand`, and `Next ▶` navigation.
- **Model & Dataset Disagreement Filters (`min_val_loss`):** Loads all 12 validation-loss minimized CSVs from `checkpoint_predictions/*-min_val_loss.csv` (`MinkLoc`, `radialCNN`, `spectral-2k/4k/10k/25k` × `TU / TP / UP`) so you can immediately find:
  - Ligands where the same model succeeded on one dataset (e.g. `UP`) and failed on another (`TU`/`TP`)
  - Ligands where different model architectures disagreed on the same dataset
  - Custom comparisons: **Correct on Model/Dataset A ✓ AND Wrong on Model/Dataset B ✗**
  - Hardest ligands where all models failed
- **Clickable Prediction Matrix → True vs. Predicted 3D Popout:** Click any cell in the `Model × Dataset (TU / TP / UP)` grid to open a synchronized popout comparing the **true ligand** against the **predicted class** (from RCSB CCD ideal 3D geometry or a real dataset exemplar, plus optional extra classes and an optional **XAI heatmap overlay** toggle) at **exact 1:1 physical Ångström scale** inside the **exact same point cloud** with synced zoom/rotation, side-by-side 2D diagrams, and size/weight comparison. *(Note: `Certainty` is always the softmax probability for the `#1 predicted class`, and `#Rank` is the rank of the `true class`.)*
- **🔬 Class Explorer Page:** Inspect any of the 91 evaluated classes (or all 1,079 PDB codes): view its canonical 2D & 3D structure, browse 2–5 real cryo-EM instances Kabsch-aligned to the same orientation & scale, inspect per-model × per-dataset `min_val_loss` accuracy and top confused classes, and compare any class against its top confusions side-by-side in 3D.
- **Presentation Mode:** Toggle **Presentation Mode** at the top of the sidebar to completely hide all prediction CSV filters, tile badges, and performance tables for clean slides and presentations.

### 3D Point-Cloud Explainability (XAI) & Faithfulness Diagnostics
- **Four Model-Agnostic Perturbation Methods** computed on raw **logit margins** ($z_c - \max_{j \neq c} z_j$, avoiding softmax saturation) for the predicted class on every ligand and additionally the true class whenever misclassified:
  1. **3D RISE / OccAM** — randomly rotated & shifted multi-scale 3D voxel-grid masking with centered signed marginal attributions
  2. **Spherical Occlusion / Point Dropping** — dual-radius FPS local spherical masking with Gaussian overlap aggregation
  3. **PointLIME / SMILE** — deterministic FPS + Lloyd 3D superpoints + locally weighted Ridge surrogate (with recorded $R^2$)
  4. **PointKernelSHAP** — antithetic Shapley-kernel WLS over 3D superpoints with exact efficiency constraint ($\sum_k \phi_k = m_{\text{full}} - m_{\emptyset}$)
- **Faithfulness & Diagnostics:** 21-step Insertion & Deletion logit-margin curves + AUCs, adaptive keep-ratio for small clouds (`< 500` pts), and diagnostic flags (`Small cloud`, `Flat attribution`, `Default-prediction`).
- **Unified Local + Docker Inference:** Runs local PyTorch checkpoints (`final_models_original_pipeline/` for `e3nn` & `radialCNN`) and Dockerized `MinkLoc3D` (`ligands-minkowski_gpu-1` via a persistent Python 3.7 batch-invariant HTTP worker `minkloc/scripts/xai_inference_worker.py` on `127.0.0.1:18900`).
- **Consolidated `float16` Memmap Storage (`xai_maps/`):** Stored as ragged CSR `attributions.f16`, `offsets.i64`, `curves.f16`, `manifest.json`, and `metrics.csv` per `<model>_<dataset>` (override directory with `LIGAND_VIZ_XAI_DIR`).
- **Inline Overlay & Dedicated `🧠 XAI Explorer`:**
  - In **Ligand & 5-Cloud Viewer**, switch **Color sparse clouds (TU/TP/UP) by → XAI Attribution (Signed)** for Blue (`−` opposing) / Neutral (`0`) / Red (`+` supporting) heatmaps with importance-weighted opacity, signed colorbar, and faithfulness metrics.
  - In **🧠 XAI Explorer**, compare **4 Methods**, **Models**, **Datasets (TU/TP/UP)**, or **Predicted vs. True** side-by-side in synchronized 3D, inspect overlaid Deletion/Insertion curves, and view the aggregate **Faithfulness Benchmark Summary** tab.
- **Precomputation CLI (`src/scripts/compute_xai.py`):**
  ```bash
  # Stratified verification sample (resumable)
  uv run -m src.scripts.compute_xai --sample-set curated --n-samples 20 --objective val_acc --preset fast --resume

  # Full 13,172-ligand test set once min_val_loss checkpoints are placed in final_models_original_pipeline/
  uv run -m src.scripts.compute_xai --sample-set all --objective min_val_loss --preset standard --resume
  ```

### 2D Structure Card & Desktop PyMOL / ChimeraX Export
- Expand **🧪 2D Chemical Structure, Ligand Metadata & PyMOL/ChimeraX Export** below the 3D viewport to view the 2D PDBeChem diagram, formula, molecular weight, voxel dimensions, point counts across all 5 clouds, and download a **PyMOL / ChimeraX `.zip` bundle** containing:
  - `<sample>_ligand.cif` (aligned experimental coordinates + chemical bonds)
  - `<sample>_no_threshold.mrc` & `<sample>_thresholded.mrc` (standard CCP4/MRC2014 maps)
  - `<sample>_{TU,TP,UP}.pdb` (pseudo-atom point clouds with B-factor = relative density)
  - `open_in_pymol.pml` and `open_in_chimerax.cxc` ready-to-run scripts (`pymol open_in_pymol.pml` / `chimerax open_in_chimerax.cxc`).

---

## Other Visualization Tools & Tests

- **Legacy standalone Transform Stack Playground:**
  ```bash
  uv run streamlit run src/visualizations/blob_visualization.py
  ```
- **CLI single-blob renderer:**
  ```bash
  uv run python -m src.visualizations.render_blob path/to/blob.npz --mode both --out fig.html
  ```
- **Run automated tests:**
  ```bash
  uv run python -m unittest src/xai/test_xai.py src/visualizations/test_visualizations.py -v
  uv run python -m src.visualizations.blob_kind
  ```
