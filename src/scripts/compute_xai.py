"""CLI entry point to precompute modular 3D point-cloud XAI maps & faithfulness metrics.

Examples:
    # Curated 30-ligand verification sample across all ready val_acc models (e3nn + MinkLoc):
    uv run -m src.scripts.compute_xai --sample-set curated --n-samples 30 --objective val_acc

    # Full 13,172-sample precomputation (resumable):
    uv run -m src.scripts.compute_xai --sample-set all --objective min_val_loss --resume
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.visualizations.data_index import build_or_load_catalog
from src.xai import DATASETS, DATASET_TO_CLOUD_KEY, MODELS
from src.xai.adapters import (
    CheckpointSpec,
    MinkLocAdapter,
    ModelAdapter,
    RadialCNNAdapter,
    SpectralAdapter,
    discover_checkpoints,
)
from src.xai.runner import explain_sample, select_curated_samples
from src.xai.storage import XaiStoreWriter, store_dir_for
from src.xai.targets import load_reference_predictions
from src.xai.types import PointCloudSample, XaiConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--models",
        nargs="+",
        choices=list(MODELS),
        default=list(MODELS),
        help="Model families to run (default: all available).",
    )
    p.add_argument(
        "--datasets",
        nargs="+",
        choices=list(DATASETS),
        default=list(DATASETS),
        help="Datasets to run: TU, TP, UP (default: all three).",
    )
    p.add_argument(
        "--objective",
        choices=["val_acc", "min_val_loss"],
        default="val_acc",
        help="Checkpoint objective to load (val_acc for current *-acc checkpoints, min_val_loss once ready).",
    )
    p.add_argument(
        "--sample-set",
        choices=["curated", "all"],
        default="curated",
        help="Run a stratified curated sample or the full 13,172-ligand test set.",
    )
    p.add_argument(
        "--n-samples",
        type=int,
        default=30,
        help="Number of ligands when --sample-set curated (default: 30).",
    )
    p.add_argument(
        "--sample-ids",
        nargs="+",
        default=None,
        help="Explicit list of sample_ids to compute (overrides --sample-set).",
    )
    p.add_argument(
        "--preset",
        choices=["fast", "standard", "hq"],
        default="standard",
        help="Perturbation budget preset (fast / standard / hq).",
    )
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--flush-every", type=int, default=10, help="Flush memmap & manifest every K samples.")
    p.add_argument(
        "--local-checkpoints-dir",
        type=Path,
        default=REPO_ROOT / "final_models_original_pipeline",
    )
    p.add_argument(
        "--minkloc-root",
        type=Path,
        default=REPO_ROOT / "minkloc",
    )
    p.add_argument(
        "--predictions-dir",
        type=Path,
        default=REPO_ROOT / "checkpoint_predictions",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "xai_maps",
    )
    p.add_argument("--minkloc-url", default="http://127.0.0.1:18900")
    p.add_argument("--docker-container", default="ligands-minkowski_gpu-1")
    p.add_argument(
        "--no-auto-start-docker",
        action="store_true",
        help="Do not automatically start ligands-minkowski_gpu-1 / xai_inference_worker.py.",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Skip samples already committed in xai_maps/<model>_<dataset>/.",
    )
    return p.parse_args()


def _build_adapter(spec: CheckpointSpec, args: argparse.Namespace) -> ModelAdapter:
    if spec.model == "spectral":
        return SpectralAdapter(
            checkpoint_path=spec.path,
            dataset_name=spec.dataset,
            objective=spec.objective,
        )
    if spec.model == "radialCNN":
        return RadialCNNAdapter(
            checkpoint_path=spec.path,
            dataset_name=spec.dataset,
            objective=spec.objective,
        )
    if spec.model == "minkloc":
        return MinkLocAdapter(
            checkpoint_path=spec.path,
            dataset_name=spec.dataset,
            objective=spec.objective,
            worker_url=args.minkloc_url,
            container_name=args.docker_container,
            auto_start_docker=not args.no_auto_start_docker,
        )
    raise ValueError(f"Unsupported model: {spec.model}")


def main() -> None:
    args = parse_args()
    cfg = XaiConfig.from_preset(args.preset, batch_size=args.batch_size, seed=args.seed)

    found_specs, missing_pairs = discover_checkpoints(
        models=args.models,
        datasets=args.datasets,
        objective=args.objective,
        local_checkpoints_dir=args.local_checkpoints_dir,
        minkloc_root=args.minkloc_root,
    )
    if missing_pairs:
        missing_str = ", ".join(f"{m}/{d}" for m, d in missing_pairs)
        print(f"[compute_xai] Skipping unavailable checkpoints ({args.objective}): {missing_str}")
    if not found_specs:
        raise FileNotFoundError(
            f"No matching checkpoints found for models={args.models}, datasets={args.datasets}, "
            f"objective={args.objective} in {args.local_checkpoints_dir} or {args.minkloc_root}"
        )

    catalog = build_or_load_catalog()

    # Determine shared sample list across all runs
    if args.sample_ids:
        sample_ids = list(args.sample_ids)
    elif args.sample_set == "curated":
        sample_ids = select_curated_samples(
            predictions_dir=args.predictions_dir,
            catalog=catalog,
            n_samples=args.n_samples,
            objective=args.objective,
            seed=args.seed,
        )
    else:
        _, ref_rows_any = load_reference_predictions(
            args.predictions_dir, found_specs[0].model, found_specs[0].dataset, args.objective
        )
        sample_ids = sorted(ref_rows_any.keys())

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.sample_set == "curated" and not args.sample_ids:
        (args.output_dir / "curated_sample_ids.json").write_text(
            json.dumps({"objective": args.objective, "seed": args.seed, "sample_ids": sample_ids}, indent=2),
            encoding="utf-8",
        )

    print(
        f"[compute_xai] Running {len(found_specs)} model(s) x {len(sample_ids)} sample(s) "
        f"(preset={args.preset}, objective={args.objective}, batch_size={cfg.batch_size})"
    )

    for spec in found_specs:
        t0 = time.perf_counter()
        print(f"\n=== {spec.model} | {spec.dataset} | {spec.objective} ({spec.path.name}) ===")
        classes, ref_rows = load_reference_predictions(
            args.predictions_dir, spec.model, spec.dataset, spec.objective
        )
        class_to_idx = {c: i for i, c in enumerate(classes)}
        cloud_key = DATASET_TO_CLOUD_KEY[spec.dataset]

        adapter = _build_adapter(spec, args)
        store_dir = store_dir_for(args.output_dir, spec.model, spec.dataset)
        writer = XaiStoreWriter(
            store_dir=store_dir,
            model=spec.model,
            dataset=spec.dataset,
            objective=spec.objective,
            checkpoint_path=spec.path,
            classes=classes,
            config_dict=cfg.to_dict(),
            curve_steps=cfg.curve_steps,
            resume=args.resume,
        )

        try:
            empty_logits = adapter.predict_empty()
            done_now = 0
            skipped = 0
            mismatches = 0
            misclassified = 0
            ins_gaps: list[float] = []

            for idx_s, sid in enumerate(sample_ids, start=1):
                if args.resume and writer.is_sample_done(sid):
                    skipped += 1
                    continue

                npz_path = catalog.resolve_path(sid, cloud_key)
                if npz_path is None or not npz_path.is_file():
                    print(f"  [warn] missing {cloud_key} file for {sid}; skipping")
                    continue

                ref_row = ref_rows.get(sid)
                if ref_row is None:
                    entry = catalog.get(sid)
                    true_cls = entry["mapped_class"] if entry else ""
                else:
                    true_cls = ref_row["true_class"].strip()
                if true_cls not in class_to_idx:
                    print(f"  [warn] unknown true_class {true_cls!r} for {sid}; skipping")
                    continue

                sample = PointCloudSample.from_npz(
                    path=npz_path,
                    sample_id=sid,
                    dataset=spec.dataset,
                    true_class=true_cls,
                    true_class_idx=class_to_idx[true_cls],
                )
                parity_row = ref_row if (ref_row and "predicted_class" in ref_row) else None
                baseline, target_results = explain_sample(
                    sample=sample,
                    adapter=adapter,
                    classes=classes,
                    cfg=cfg,
                    ref_csv_row=parity_row,
                    empty_logits=empty_logits,
                )
                writer.append_sample(sid, sample.n_points, baseline, target_results)
                done_now += 1
                if baseline.eval_mismatch:
                    mismatches += 1
                if baseline.is_misclassified:
                    misclassified += 1
                # Track pred ins-del gap across 4 methods
                pred_faith = target_results[0][2]
                ins_gaps.append(float(np.mean([fr.ins_del_gap for fr in pred_faith.values()])))

                if done_now % max(1, args.flush_every) == 0:
                    writer.flush()
                    elapsed = time.perf_counter() - t0
                    rate = done_now / max(elapsed, 1e-6)
                    print(
                        f"  [{idx_s}/{len(sample_ids)}] computed={done_now} skipped={skipped} "
                        f"mismatches={mismatches} ({rate:.2f} samples/s, {elapsed:.1f}s)"
                    )

            writer.flush()
            elapsed = time.perf_counter() - t0
            mean_gap = float(np.mean(ins_gaps)) if ins_gaps else float("nan")
            print(
                f"Done {spec.model}/{spec.dataset}: computed={done_now}, skipped={skipped}, "
                f"misclassified={misclassified}, eval_mismatches={mismatches}, "
                f"mean(Ins-Del gap)={mean_gap:.3f}, time={elapsed:.1f}s -> {store_dir}"
            )
        finally:
            writer.close()
            adapter.close()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
