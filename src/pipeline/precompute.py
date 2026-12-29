"""Automatic precomputation and caching of radial-spherical harmonic coefficients."""

import math
from functools import partial
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.models.spectral.spherical_harmonics import sh_coefficients
from src.pipeline.dataset import BlobDataset
from src.pipeline.global_statistics import complete_input_statistics


def transform_spectral(npz, max_points: int = 2000):
    """Prepare padded coordinate and intensity input with shape ``(max_points, 4)``."""
    coords = npz["indices"].astype(np.float32)
    if coords.shape[0] > max_points:
        raise ValueError(f"Spectral input contains {coords.shape[0]} points; maximum is {max_points}.")
    intensity = np.maximum(npz["values"].astype(np.float32), 0.0)
    points = np.zeros((max_points, 4), dtype=np.float32)
    points[: coords.shape[0], :3] = coords
    points[: coords.shape[0], 3] = intensity
    return torch.from_numpy(points)


def _transform_spectral_full(npz):
    """Prepare unpadded coordinate and intensity input with shape ``(N, 4)`` for --full datasets."""
    coords = npz["indices"].astype(np.float32)
    intensity = np.maximum(npz["values"].astype(np.float32), 0.0)
    points = np.concatenate([coords, intensity[:, None]], axis=1)
    return torch.from_numpy(points)


class PrecomputedLoader:
    """In-memory GPU tensor loader compatible with train.py's _merge_loaders."""

    def __init__(self, pt_path: Path, batch_size: int, shuffle: bool, device: torch.device):
        data = torch.load(pt_path, map_location="cpu", weights_only=False)
        self.x = data["x"].to(device)
        self.y = data["y"].to(device)
        self.g = data["g"].to(device)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.device = device

    def __len__(self):
        return math.ceil(len(self.y) / self.batch_size)

    def __iter__(self):
        n = len(self.y)
        idx = (
            torch.randperm(n, device=self.device)
            if self.shuffle
            else torch.arange(n, device=self.device)
        )
        for start in range(0, n, self.batch_size):
            b = idx[start : start + self.batch_size]
            yield self.x[b], self.y[b], self.g[b]


def _find_compatible_cache(
    cache_root: Path,
    dataset_name: str,
    lmax: int,
    n_shells: int,
    r_max: float,
    n_channels: int,
) -> Path | None:
    """Reuse an existing cache with the same radial config and lmax >= requested lmax."""
    if not cache_root.exists():
        return None
    suffix = f"_shells{n_shells}_rmax{r_max:.4f}_ch{n_channels}"
    prefix = f"{dataset_name}_lmax"
    best_dir, best_lmax = None, None
    for candidate in cache_root.iterdir():
        if not candidate.is_dir():
            continue
        name = candidate.name
        if not (name.startswith(prefix) and name.endswith(suffix)):
            continue
        try:
            cand_lmax = int(name[len(prefix) : -len(suffix)])
        except ValueError:
            continue
        if cand_lmax >= lmax and all((candidate / f"{s}.pt").exists() for s in ("train", "val", "test")):
            if best_lmax is None or cand_lmax < best_lmax:
                best_lmax, best_dir = cand_lmax, candidate
    return best_dir


@torch.no_grad()
def _precompute_dataset(
    cfg: DictConfig,
    data_dir: Path,
    cache_dir: Path,
    *,
    lmax: int,
    n_shells: int,
    r_max: float,
    n_channels: int,
    device: torch.device,
) -> None:
    splits = ("train", "val", "test")
    classes = sorted(
        {
            d.name
            for s in splits
            for d in (data_dir / s).iterdir()
            if d.is_dir()
        }
    )
    label_to_idx = {name: i for i, name in enumerate(classes)}
    is_full = data_dir.name.endswith("_full")
    transform = (
        _transform_spectral_full
        if is_full
        else partial(transform_spectral, max_points=int(cfg.data.max_points))
    )
    chunk_size = int(cfg.model.chunk_size)
    loader_bs = 1 if is_full else chunk_size
    num_workers = min(int(cfg.machine.num_workers), 8)
    cache_dir.mkdir(parents=True, exist_ok=True)

    for split in splits:
        dataset = BlobDataset(
            path=str(data_dir / split),
            transform=transform,
            global_transform=complete_input_statistics,
            normalize=cfg.train.normalize_data,
            cache=False,
            num_workers=num_workers,
            label_to_idx=label_to_idx,
        )
        loader = DataLoader(
            dataset,
            batch_size=loader_bs,
            shuffle=False,
            num_workers=num_workers,
        )

        coeffs_list, labels_list, globals_list = [], [], []
        for x, y, g in tqdm(loader, desc=f"Precomputing {split} (lmax={lmax})"):
            coeff = sh_coefficients(
                x.to(device).float(),
                lmax=lmax,
                n_shells=n_shells,
                r_max=r_max,
                n_channels=n_channels,
                chunk=loader_bs,
            ).cpu()
            coeffs_list.append(coeff)
            labels_list.append(torch.as_tensor(y).reshape(-1).long())
            globals_list.append(torch.as_tensor(g, dtype=torch.float32))

        torch.save(
            {
                "x": torch.cat(coeffs_list, dim=0),
                "y": torch.cat(labels_list, dim=0),
                "g": torch.cat(globals_list, dim=0),
                "classes": classes,
                "lmax": lmax,
                "n_shells": n_shells,
                "r_max": r_max,
                "n_channels": n_channels,
            },
            cache_dir / f"{split}.pt",
        )


def load_or_precompute_spectral(cfg: DictConfig, cache_root: Path = Path(".cache/spectral")):
    """Return (train_loader, val_loader, test_loader) of precomputed harmonic tensors."""
    data_dir = Path(cfg.paths.data_dir)
    model_cfg = cfg.model
    lmax = int(model_cfg.lmax)
    n_shells = int(model_cfg.n_shells)
    r_max = float(model_cfg.r_max)
    n_channels = int(model_cfg.n_channels)
    batch_size = int(cfg.machine.batch_size)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cache_dir = _find_compatible_cache(cache_root, data_dir.name, lmax, n_shells, r_max, n_channels)
    if cache_dir is not None:
        print(f"Using cached spectral precomputation: {cache_dir}")
    else:
        cache_dir = cache_root / f"{data_dir.name}_lmax{lmax}_shells{n_shells}_rmax{r_max:.4f}_ch{n_channels}"
        print(f"Precomputing spectral coefficients into {cache_dir} ...")
        _precompute_dataset(
            cfg,
            data_dir,
            cache_dir,
            lmax=lmax,
            n_shells=n_shells,
            r_max=r_max,
            n_channels=n_channels,
            device=device,
        )

    train_loader = PrecomputedLoader(cache_dir / "train.pt", batch_size, True, device)
    val_loader = PrecomputedLoader(cache_dir / "val.pt", batch_size, False, device)
    test_loader = PrecomputedLoader(cache_dir / "test.pt", batch_size, False, device)
    return train_loader, val_loader, test_loader