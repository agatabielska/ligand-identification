"""Dataset discovery, caching, and point-cloud loading across all 5 blob variants.

All 5 datasets share the exact same 3D voxel grid shape per ligand in CCP4/MRC
``(z, y, x)`` axis ordering at ``0.2 Å / voxel``. Loading converts coordinates to
right-handed physical Ångström ``(X, Y, Z)`` so every point cloud aligns directly
with experimental RCSB PDB atomic coordinates.
"""

from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = Path(__file__).resolve().parent / ".cache"
VOXEL_SIZE_ANGSTROM = 0.2
INDEX_VERSION = 1


@dataclass(frozen=True)
class CloudSpec:
    key: str
    label: str
    short_label: str
    env_var: str
    default_path: Path
    is_raw: bool
    density_sampled: bool
    pred_dataset_code: str | None  # "TU", "TP", "UP", or None for raw blobs


CLOUD_SPECS: tuple[CloudSpec, ...] = (
    CloudSpec(
        key="no_threshold",
        label="NoThreshold (Raw)",
        short_label="NoThreshold",
        env_var="LIGAND_VIZ_NO_THRESHOLD_DIR",
        default_path=REPO_ROOT / "data" / "NoThresholdBlobs",
        is_raw=True,
        density_sampled=False,
        pred_dataset_code=None,
    ),
    CloudSpec(
        key="thresholded",
        label="Thresholded (Raw)",
        short_label="Thresholded",
        env_var="LIGAND_VIZ_THRESHOLDED_DIR",
        default_path=Path("/home/ajurga/ligand-identification/data/cryoem_blobs"),
        is_raw=True,
        density_sampled=False,
        pred_dataset_code=None,
    ),
    CloudSpec(
        key="thresholded_uniform",
        label="Thresholded Uniform",
        short_label="TU",
        env_var="LIGAND_VIZ_TU_DIR",
        default_path=Path(
            "/home/ajurga/ligand-identification/data/thresholded_transform_uniform_2000pts"
        ),
        is_raw=False,
        density_sampled=False,
        pred_dataset_code="TU",
    ),
    CloudSpec(
        key="thresholded_probabilistic",
        label="Thresholded Probabilistic",
        short_label="TP",
        env_var="LIGAND_VIZ_TP_DIR",
        default_path=Path(
            "/home/ajurga/ligand-identification/data/thresholded_transform_probabilistic_2000pts"
        ),
        is_raw=False,
        density_sampled=True,
        pred_dataset_code="TP",
    ),
    CloudSpec(
        key="unthresholded_probabilistic",
        label="Unthresholded Probabilistic",
        short_label="UP",
        env_var="LIGAND_VIZ_UP_DIR",
        default_path=Path(
            "/home/ajurga/ligand-identification/data/unthresholded_transform_probabilistic_2000pts"
        ),
        is_raw=False,
        density_sampled=True,
        pred_dataset_code="UP",
    ),
)

CLOUD_SPEC_BY_KEY: dict[str, CloudSpec] = {spec.key: spec for spec in CLOUD_SPECS}


@dataclass(frozen=True)
class CloudData:
    key: str
    label: str
    coords_xyz: np.ndarray  # (N, 3) float32 in physical Ångström
    values: np.ndarray  # (N,) float32
    values_norm: np.ndarray  # (N,) float32 in [0, 1]
    shape_zyx: tuple[int, int, int]
    shape_xyz: tuple[int, int, int]
    total_nonzero: int
    displayed_count: int
    vmin: float
    vmax: float
    is_sparse: bool
    density_sampled: bool


def resolve_dataset_dirs(overrides: dict[str, Path | str] | None = None) -> dict[str, Path]:
    """Resolve the 5 dataset root directories from overrides -> env vars -> defaults."""
    resolved: dict[str, Path] = {}
    overrides = overrides or {}
    for spec in CLOUD_SPECS:
        if spec.key in overrides and overrides[spec.key]:
            p = Path(overrides[spec.key])
        elif os.environ.get(spec.env_var):
            p = Path(os.environ[spec.env_var])
        else:
            p = spec.default_path
        resolved[spec.key] = p
    return resolved


def load_ligand_mapping(
    path: Path = REPO_ROOT / "data" / "ligand_mapping.csv",
) -> dict[str, str]:
    """Load raw ligand code -> cluster class mapping (e.g. GTP -> GTP-like)."""
    if not path.exists():
        return {}
    mapping: dict[str, str] = {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if len(row) >= 2:
                mapping[row[0].strip()] = row[1].strip()
    return mapping


def parse_sample_id(sample_id: str) -> tuple[str, str, str, str]:
    """Parse ``<PDB_ID>_<CHAIN>_<RESSEQ>_<COMP_ID>`` into 4 components."""
    parts = sample_id.split("_")
    if len(parts) >= 4:
        return parts[0].upper(), parts[1], parts[2], parts[-1]
    return "", "", "", ""


def _scan_npz_dir(root: Path) -> dict[str, str]:
    """Fast recursive os.scandir mapping stem -> POSIX relative path string."""
    found: dict[str, str] = {}
    if not root.exists():
        return found
    root_str = str(root)
    stack = [root_str]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                for entry in it:
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(entry.path)
                    elif entry.name.endswith(".npz"):
                        stem = entry.name[:-4]
                        rel = os.path.relpath(entry.path, root_str)
                        found[stem] = rel
        except OSError:
            continue
    return found


def _extract_split_and_class(rel_path: str) -> tuple[str, str]:
    """Extract (split, class_dir) from ``train/LMT/7R46_j_101_LMT.npz``."""
    parts = Path(rel_path).parts
    if len(parts) >= 3 and parts[0] in ("train", "val", "test"):
        return parts[0], parts[1]
    if len(parts) >= 2:
        return "", parts[0]
    return "", ""


class DatasetCatalog:
    """In-memory catalog of all indexed ligands across the 5 point cloud directories."""

    def __init__(
        self,
        dirs: dict[str, Path],
        entries: dict[str, dict[str, Any]],
    ) -> None:
        self.dirs = dirs
        self.entries = entries
        self.sample_ids: list[str] = sorted(entries.keys())
        self.comp_ids: list[str] = sorted({e["comp_id"] for e in entries.values() if e["comp_id"]})
        self.mapped_classes: list[str] = sorted(
            {e["mapped_class"] for e in entries.values() if e["mapped_class"]}
        )
        self.splits: list[str] = sorted({e["split"] for e in entries.values() if e["split"]})

    def __len__(self) -> int:
        return len(self.entries)

    def get(self, sample_id: str) -> dict[str, Any] | None:
        return self.entries.get(sample_id)

    def resolve_path(self, sample_id: str, cloud_key: str) -> Path | None:
        entry = self.entries.get(sample_id)
        if not entry:
            return None
        rel = entry["rel_paths"].get(cloud_key)
        if not rel:
            return None
        return self.dirs[cloud_key] / rel

    def available_clouds(self, sample_id: str) -> list[str]:
        entry = self.entries.get(sample_id)
        if not entry:
            return []
        return [spec.key for spec in CLOUD_SPECS if spec.key in entry["rel_paths"]]


def build_or_load_catalog(
    overrides: dict[str, Path | str] | None = None,
    cache_path: Path | None = None,
    force_rebuild: bool = False,
) -> DatasetCatalog:
    """Build or load the cached dataset index spanning all 5 point-cloud folders."""
    dirs = resolve_dataset_dirs(overrides)
    dir_signature = {k: str(v.resolve()) if v.exists() else str(v) for k, v in dirs.items()}
    cache_file = cache_path or (CACHE_DIR / f"dataset_index_v{INDEX_VERSION}.json")

    if not force_rebuild and cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if cached.get("version") == INDEX_VERSION and cached.get("dirs") == dir_signature:
                return DatasetCatalog(dirs=dirs, entries=cached["entries"])
        except Exception:
            pass

    mapping = load_ligand_mapping()
    per_cloud: dict[str, dict[str, str]] = {
        spec.key: _scan_npz_dir(dirs[spec.key]) for spec in CLOUD_SPECS
    }

    all_stems: set[str] = set()
    for stems_map in per_cloud.values():
        all_stems.update(stems_map.keys())

    entries: dict[str, dict[str, Any]] = {}
    for stem in sorted(all_stems):
        pdb_id, chain, resseq, comp_id = parse_sample_id(stem)
        rel_paths: dict[str, str] = {}
        split = ""
        folder_class = ""
        for spec in CLOUD_SPECS:
            rel = per_cloud[spec.key].get(stem)
            if rel is not None:
                rel_paths[spec.key] = rel
                if not spec.is_raw and not split:
                    split, folder_class = _extract_split_and_class(rel)

        mapped_class = folder_class or mapping.get(comp_id, comp_id)
        entries[stem] = {
            "pdb_id": pdb_id,
            "chain": chain,
            "resseq": resseq,
            "comp_id": comp_id,
            "mapped_class": mapped_class,
            "split": split,
            "rel_paths": rel_paths,
        }

    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(
            json.dumps({"version": INDEX_VERSION, "dirs": dir_signature, "entries": entries}),
            encoding="utf-8",
        )
    except OSError:
        pass

    return DatasetCatalog(dirs=dirs, entries=entries)


def load_dense_zyx(path: Path) -> np.ndarray:
    """Load any dense or sparse blob `.npz` as a dense 3D float32 array in `(z, y, x)` order."""
    with np.load(path) as f:
        if {"indices", "values", "shape"} <= set(f.files):
            shape = tuple(int(x) for x in f["shape"])
            dense = np.zeros(shape, dtype=np.float32)
            idx = f["indices"]
            if len(idx):
                dense[tuple(idx.T)] = f["values"].astype(np.float32)
            return dense
        arr = f[f.files[0]].astype(np.float32)
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D array in {path}, got shape {arr.shape}")
        return arr


def load_cloud(
    path: Path,
    cloud_key: str,
    floor_frac: float = 0.0,
    max_points: int = 0,
    voxel_size: float = VOXEL_SIZE_ANGSTROM,
) -> CloudData:
    """Load a dense or sparse `.npz` point cloud into physical Ångström `(X, Y, Z)` coordinates."""
    spec = CLOUD_SPEC_BY_KEY.get(cloud_key)
    label = spec.label if spec else cloud_key
    density_sampled = spec.density_sampled if spec else False

    with np.load(path) as f:
        if {"indices", "values", "shape"} <= set(f.files):
            is_sparse = True
            shape_zyx = tuple(int(x) for x in f["shape"])
            idx_zyx = f["indices"].astype(np.int32)
            raw_vals = f["values"].astype(np.float32)
            pos_mask = raw_vals > 0
            idx_zyx = idx_zyx[pos_mask]
            raw_vals = raw_vals[pos_mask]
        else:
            is_sparse = False
            dense = f[f.files[0]]
            if dense.ndim != 3:
                raise ValueError(f"Expected 3D grid in {path}, got {dense.ndim}D")
            shape_zyx = tuple(int(x) for x in dense.shape)
            idx_zyx = np.argwhere(dense > 0).astype(np.int32)
            raw_vals = dense[tuple(idx_zyx.T)].astype(np.float32) if len(idx_zyx) else np.empty(0, np.float32)

    total_nonzero = int(len(raw_vals))
    vmax_all = float(raw_vals.max()) if total_nonzero else 0.0
    vmin_all = float(raw_vals.min()) if total_nonzero else 0.0

    if total_nonzero and floor_frac > 0.0:
        cut = floor_frac * vmax_all
        keep = raw_vals > cut
        idx_zyx = idx_zyx[keep]
        raw_vals = raw_vals[keep]

    if max_points > 0 and len(idx_zyx) > max_points:
        rng = np.random.default_rng(0)
        sel = rng.choice(len(idx_zyx), size=max_points, replace=False)
        sel.sort()
        idx_zyx = idx_zyx[sel]
        raw_vals = raw_vals[sel]

    if len(raw_vals):
        vmin = float(raw_vals.min())
        vmax = float(raw_vals.max())
        rng_val = vmax - vmin
        values_norm = ((raw_vals - vmin) / (rng_val + 1e-9)).astype(np.float32)
        # Reverse (z, y, x) -> (x, y, z) and scale to physical Ångström
        coords_xyz = (idx_zyx[:, [2, 1, 0]].astype(np.float32)) * np.float32(voxel_size)
    else:
        vmin, vmax = vmin_all, vmax_all
        values_norm = np.empty(0, dtype=np.float32)
        coords_xyz = np.empty((0, 3), dtype=np.float32)

    shape_xyz = (shape_zyx[2], shape_zyx[1], shape_zyx[0])
    return CloudData(
        key=cloud_key,
        label=label,
        coords_xyz=coords_xyz,
        values=raw_vals,
        values_norm=values_norm,
        shape_zyx=shape_zyx,
        shape_xyz=shape_xyz,
        total_nonzero=total_nonzero,
        displayed_count=int(len(raw_vals)),
        vmin=vmin,
        vmax=vmax,
        is_sparse=is_sparse,
        density_sampled=density_sampled,
    )
