"""Deterministic disjoint multi-resolution preprocessing for unthresholded blobs.

Creates 500, 1000, 1500, and 2000 point probabilistic datasets in a single read
pass over ``data/NoThresholdBlobs``, guaranteeing:
1. Raw files from ``/home/data/NoThresholdBlobs`` are copied (never moved) if missing.
2. Train/val/test split and 79-class grouping match ``main`` / ``ajurga`` exactly.
3. For each ligand blob, the 500, 1000, 1500, and 2000 point clouds draw strictly
   different (pairwise-disjoint) voxels whenever ``n_positive >= sum(point_counts)``;
   if a blob has fewer positive voxels, the ligand is always preserved with minimal
   overlap across subsets.
4. Post-preprocessing verification asserts that every generated file lands in the
   exact same ``split/class/filename.npz`` folder as the reference ``ajurga`` split.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm

from src.utils.sampling_strategies import disjoint_probabilistic_sample


DEFAULT_SOURCE_RAW_DIR = Path("/home/data/NoThresholdBlobs")
DEFAULT_LOCAL_RAW_DIR = Path("data/NoThresholdBlobs")
DEFAULT_CRYOEM_DIR = Path("data/cryoem_blobs")
DEFAULT_LIGAND_MAPPING = Path("data/ligand_mapping.csv")
DEFAULT_REFERENCE_SPLIT_DIR = Path(
    "/home/ajurga/ligand-identification/data/unthresholded_transform_probabilistic_2000pts"
)
DEFAULT_OUTPUT_PREFIX = Path("data/unthresholded_transform_probabilistic")


def load_ligand_mapping(mapping_path: Path) -> dict[str, str]:
    """Load raw ligand -> grouped cluster mapping from CSV."""
    if not mapping_path.is_file():
        raise FileNotFoundError(f"Ligand mapping CSV not found: {mapping_path}")
    with mapping_path.open(newline="") as handle:
        rows = csv.reader(handle)
        next(rows, None)
        return {row[0]: row[1] for row in rows if len(row) >= 2 and row[0] and row[1]}


def extract_pdb_id(file_path: Path) -> str:
    return file_path.stem.split("_")[0].upper()


def extract_ligand_code(filename: str) -> str:
    return Path(filename).stem.split("_")[-1]


def ensure_local_raw_blobs(
    source_raw_dir: Path,
    local_raw_dir: Path,
    cryoem_dir: Path,
    reference_split_dir: Path | None = None,
) -> dict[str, Path]:
    """Ensure all needed NoThresholdBlobs exist locally by copying (never moving)."""
    local_raw_dir.mkdir(parents=True, exist_ok=True)
    local_index: dict[str, Path] = {
        path.name: path for path in local_raw_dir.glob("**/*.npz")
    }

    required_names: set[str] = set()
    if cryoem_dir.is_dir():
        required_names = {path.name for path in cryoem_dir.glob("**/*.npz")}
    elif reference_split_dir is not None and reference_split_dir.is_dir():
        required_names = {path.name for path in reference_split_dir.glob("*/*/*.npz")}
    else:
        required_names = set(local_index.keys())

    missing = sorted(required_names - set(local_index.keys()))
    if missing:
        if not source_raw_dir.is_dir():
            raise FileNotFoundError(
                f"{len(missing)} raw blobs missing in {local_raw_dir}, "
                f"and source directory does not exist: {source_raw_dir}"
            )
        print(
            f"Copying {len(missing)} missing raw blobs from {source_raw_dir} "
            f"to {local_raw_dir} (copy only, source untouched)..."
        )
        source_index: dict[str, Path] | None = None
        for name in tqdm(missing, desc="Copying raw blobs"):
            src = source_raw_dir / name
            if not src.is_file():
                if source_index is None:
                    source_index = {p.name: p for p in source_raw_dir.glob("**/*.npz")}
                src = source_index.get(name)
            if src is None or not src.is_file():
                raise FileNotFoundError(f"Raw blob {name} not found in {source_raw_dir}")
            ligand = extract_ligand_code(name)
            dest_dir = local_raw_dir / ligand
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = dest_dir / name
            shutil.copy2(src, dest)
            local_index[name] = dest
    else:
        print(
            f"All {len(required_names)} required raw blobs are already present in "
            f"{local_raw_dir} (0 files copied)."
        )

    return {name: local_index[name] for name in sorted(required_names)}


def compute_main_grouped_split(
    raw_files_by_name: dict[str, Path],
    ligand_mapping: dict[str, str],
    threshold: int = 50,
    n_splits: int = 5,
    random_state: int = 42,
) -> list[tuple[Path, str, str]]:
    """Reproduce the exact main/ajurga 79-class StratifiedGroupKFold split.

    Returns a list of ``(raw_file_path, split_name, mapped_class)`` tuples.
    """
    # 1. Group raw files by raw ligand code (same as cryoem_blobs/<ligand>/).
    ligand_to_files: dict[str, list[Path]] = defaultdict(list)
    for name in sorted(raw_files_by_name):
        path = raw_files_by_name[name]
        raw_ligand = path.parent.name if path.parent.name != path.parents[1].name else extract_ligand_code(name)
        ligand_to_files[raw_ligand].append(path)

    # 2. Match get_frequent_groups.sh: keep mapped clusters with >= threshold files.
    cluster_counts: dict[str, int] = defaultdict(int)
    cluster_ligands: dict[str, list[str]] = defaultdict(list)
    for raw_ligand, files in ligand_to_files.items():
        cluster = ligand_mapping.get(raw_ligand, raw_ligand)
        cluster_counts[cluster] += len(files)
        cluster_ligands[cluster].append(raw_ligand)

    frequent_raw_ligands: set[str] = set()
    for cluster, count in cluster_counts.items():
        if count >= threshold:
            frequent_raw_ligands.update(cluster_ligands[cluster])

    # 3. Match filter_cryoem_classes.sh + load_folders() sorted directory traversal:
    #    frequent ligands live in <raw_ligand>/, infrequent ones merge into rare/.
    filtered_dirs: dict[str, list[Path]] = defaultdict(list)
    for raw_ligand, files in ligand_to_files.items():
        dir_name = raw_ligand if raw_ligand in frequent_raw_ligands else "rare"
        filtered_dirs[dir_name].extend(files)

    all_files: list[Path] = []
    all_labels: list[str] = []
    all_groups: list[str] = []
    for dir_name in sorted(filtered_dirs):
        for path in sorted(filtered_dirs[dir_name], key=lambda p: p.name):
            all_files.append(path)
            all_labels.append(ligand_mapping.get(dir_name, dir_name))
            all_groups.append(extract_pdb_id(path))

    # 4. Exact StratifiedGroupKFold split selection from main/ajurga preprocess.py.
    files_arr = np.array(all_files, dtype=object)
    labels_arr = np.array(all_labels, dtype=object)
    groups_arr = np.array(all_groups, dtype=object)

    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    folds = list(splitter.split(files_arr, labels_arr, groups_arr))

    best_indices = None
    most_classes = 0
    for test_fold_idx in range(n_splits):
        for val_fold_idx in range(test_fold_idx + 1, n_splits):
            test_idx = folds[test_fold_idx][1]
            val_idx = folds[val_fold_idx][1]
            exclude = set(test_idx) | set(val_idx)
            train_idx = [i for i in range(len(files_arr)) if i not in exclude]
            intersection = (
                set(labels_arr[train_idx])
                & set(labels_arr[val_idx])
                & set(labels_arr[test_idx])
            )
            if len(intersection) > most_classes:
                most_classes = len(intersection)
                best_indices = (test_fold_idx, val_fold_idx)

    assert best_indices is not None
    test_idx = folds[best_indices[0]][1]
    val_idx = folds[best_indices[1]][1]
    exclude = set(test_idx) | set(val_idx)
    train_idx = [i for i in range(len(files_arr)) if i not in exclude]

    train_classes = set(labels_arr[train_idx])
    val_classes = set(labels_arr[val_idx])
    test_classes = set(labels_arr[test_idx])
    intersection = train_classes & val_classes & test_classes
    removed_classes = (train_classes | val_classes | test_classes) - intersection

    assignments: list[tuple[Path, str, str]] = []
    for split_name, indices in (
        ("train", train_idx),
        ("val", val_idx),
        ("test", test_idx),
    ):
        for idx in indices:
            label = str(labels_arr[idx])
            if label in removed_classes:
                label = "rare"
            assignments.append((files_arr[idx], split_name, label))

    return assignments


def _process_chunk(
    task: tuple[
        list[tuple[str, str, str]],
        dict[int, str],
        tuple[int, ...],
        int,
    ]
) -> tuple[int, int]:
    """Worker: read each raw blob once and write disjoint point clouds for all sizes."""
    entries, output_dirs, point_counts, seed = task
    processed = 0
    overlap_count = 0

    for raw_path_str, split_name, mapped_class in entries:
        raw_path = Path(raw_path_str)
        rel_path = f"{split_name}/{mapped_class}/{raw_path.name}"
        digest = hashlib.sha256(f"{seed}:{rel_path}".encode("utf-8")).digest()
        file_seed = int.from_bytes(digest[:8], "little")
        rng = np.random.default_rng(file_seed)

        with np.load(raw_path) as data:
            keys = list(data.keys())
            if len(keys) != 1:
                raise ValueError(f"Expected 1 key in {raw_path}, found {keys}")
            blob = data[keys[0]]

        samples, had_overlap = disjoint_probabilistic_sample(
            blob, point_counts=point_counts, rng=rng
        )
        if had_overlap:
            overlap_count += 1

        for k in point_counts:
            out_file = Path(output_dirs[k]) / split_name / mapped_class / raw_path.name
            np.savez_compressed(out_file, **samples[k])

        processed += 1

    return processed, overlap_count


def verify_against_reference(
    output_dirs: dict[int, Path],
    reference_dir: Path,
    point_counts: tuple[int, ...],
    disjoint_check_limit: int = 200,
) -> None:
    """Assert 100% file/folder match against reference split and check disjointness."""
    ref_rel_paths = {
        str(path.relative_to(reference_dir))
        for path in reference_dir.glob("*/*/*.npz")
    }
    print(f"\nVerifying against reference split ({len(ref_rel_paths)} files): {reference_dir}")

    for k in point_counts:
        out_dir = output_dirs[k]
        actual_rel_paths = {
            str(path.relative_to(out_dir)) for path in out_dir.glob("*/*/*.npz")
        }
        missing = ref_rel_paths - actual_rel_paths
        extra = actual_rel_paths - ref_rel_paths
        if missing or extra:
            raise AssertionError(
                f"Split mismatch for {out_dir}: {len(missing)} missing, {len(extra)} extra. "
                f"Sample missing={sorted(missing)[:5]}, sample extra={sorted(extra)[:5]}"
            )
        print(f"  [OK] {out_dir}: {len(actual_rel_paths)}/{len(ref_rel_paths)} exact folder/file matches")

    # Verify point counts and pairwise disjointness on a deterministic sample
    sample_paths = sorted(ref_rel_paths)[:disjoint_check_limit]
    overlaps = 0
    for rel in sample_paths:
        coord_sets = []
        for k in point_counts:
            with np.load(output_dirs[k] / rel) as z:
                pts = z["indices"]
                vals = z["values"]
                if len(vals) > k:
                    raise AssertionError(f"{output_dirs[k] / rel} has {len(vals)} > {k} points")
                coord_sets.append({tuple(row) for row in pts.tolist()})
        for i in range(len(coord_sets)):
            for j in range(i + 1, len(coord_sets)):
                if coord_sets[i] & coord_sets[j]:
                    overlaps += 1
                    break
            else:
                continue
            break
    print(
        f"  [OK] Disjointness spot-check on {len(sample_paths)} blobs: "
        f"{len(sample_paths) - overlaps}/{len(sample_paths)} strictly pairwise disjoint"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-raw-dir", type=Path, default=DEFAULT_SOURCE_RAW_DIR)
    parser.add_argument("--local-raw-dir", type=Path, default=DEFAULT_LOCAL_RAW_DIR)
    parser.add_argument("--cryoem-dir", type=Path, default=DEFAULT_CRYOEM_DIR)
    parser.add_argument("--ligand-mapping", type=Path, default=DEFAULT_LIGAND_MAPPING)
    parser.add_argument(
        "--reference-split-dir", type=Path, default=DEFAULT_REFERENCE_SPLIT_DIR
    )
    parser.add_argument("--output-prefix", type=Path, default=DEFAULT_OUTPUT_PREFIX)
    parser.add_argument(
        "--point-counts", type=int, nargs="+", default=[500, 1000, 1500, 2000]
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=250)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of blobs for fast smoke testing.",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip full comparison against --reference-split-dir (only for --limit tests).",
    )
    args = parser.parse_args()

    t0 = time.time()
    point_counts = tuple(args.point_counts)

    # 1. Copy missing raw blobs (never move).
    raw_files_by_name = ensure_local_raw_blobs(
        source_raw_dir=args.source_raw_dir,
        local_raw_dir=args.local_raw_dir,
        cryoem_dir=args.cryoem_dir,
        reference_split_dir=args.reference_split_dir,
    )

    # 2. Compute exact main/ajurga 79-class split.
    ligand_mapping = load_ligand_mapping(args.ligand_mapping)
    assignments = compute_main_grouped_split(
        raw_files_by_name=raw_files_by_name,
        ligand_mapping=ligand_mapping,
        threshold=50,
        n_splits=5,
        random_state=42,
    )

    split_counts = defaultdict(int)
    split_classes = defaultdict(set)
    computed_rel_paths: set[str] = set()
    for raw_path, split_name, mapped_class in assignments:
        split_counts[split_name] += 1
        split_classes[split_name].add(mapped_class)
        computed_rel_paths.add(f"{split_name}/{mapped_class}/{raw_path.name}")

    print("\nComputed split summary:")
    for split_name in ("train", "val", "test"):
        print(
            f"  {split_name:5s}: {split_counts[split_name]} files "
            f"({len(split_classes[split_name])} classes)"
        )

    # Pre-flight verification against ajurga's split before doing heavy work.
    if args.reference_split_dir.is_dir() and not args.skip_verify:
        ref_rel_paths = {
            str(p.relative_to(args.reference_split_dir))
            for p in args.reference_split_dir.glob("*/*/*.npz")
        }
        if computed_rel_paths != ref_rel_paths:
            missing = ref_rel_paths - computed_rel_paths
            extra = computed_rel_paths - ref_rel_paths
            raise AssertionError(
                f"Pre-flight split mismatch vs {args.reference_split_dir}: "
                f"{len(missing)} missing, {len(extra)} extra. "
                f"Sample missing={sorted(missing)[:5]}, sample extra={sorted(extra)[:5]}"
            )
        print(
            f"[OK] Pre-flight check: all {len(computed_rel_paths)} file assignments "
            f"match {args.reference_split_dir} 100%!"
        )

    if args.limit is not None:
        assignments = assignments[: args.limit]
        print(f"Limiting run to first {len(assignments)} files (--limit).")

    # 3. Pre-create output directories for all point counts, splits, and classes.
    output_dirs: dict[int, Path] = {
        k: Path(f"{args.output_prefix}_{k}pts") for k in point_counts
    }
    for k, out_dir in output_dirs.items():
        for split_name in ("train", "val", "test"):
            for cls_name in split_classes[split_name]:
                (out_dir / split_name / cls_name).mkdir(parents=True, exist_ok=True)

    # 4. Run single-pass deterministic disjoint sampling in parallel.
    serial_entries = [
        (str(raw_path), split_name, mapped_class)
        for raw_path, split_name, mapped_class in assignments
    ]
    out_dirs_str = {k: str(v) for k, v in output_dirs.items()}
    chunks = [
        (
            serial_entries[i : i + args.chunk_size],
            out_dirs_str,
            point_counts,
            args.seed,
        )
        for i in range(0, len(serial_entries), args.chunk_size)
    ]

    total_processed = 0
    total_overlaps = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        with tqdm(total=len(serial_entries), desc="Sampling disjoint point clouds") as bar:
            for processed, overlap_count in pool.map(_process_chunk, chunks):
                total_processed += processed
                total_overlaps += overlap_count
                bar.update(processed)

    elapsed = time.time() - t0
    print(
        f"\nProcessed {total_processed} blobs into {len(point_counts)} datasets "
        f"in {elapsed:.1f}s ({total_overlaps} blobs had < {sum(point_counts)} positive voxels "
        "and used minimal-overlap fallback)."
    )

    # 5. Post-generation verification against ajurga's reference split.
    if args.reference_split_dir.is_dir() and not args.skip_verify and args.limit is None:
        verify_against_reference(output_dirs, args.reference_split_dir, point_counts)


if __name__ == "__main__":
    main()
