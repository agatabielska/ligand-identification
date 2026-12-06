"""High-level orchestration for single-sample XAI computation and curated sample selection."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from src.visualizations.data_index import DatasetCatalog
from src.visualizations.predictions_index import load_predictions_catalog
from src.xai.adapters.base import ModelAdapter
from src.xai.methods import (
    explain_point_kernelshap,
    explain_point_lime,
    explain_rise_occam,
    explain_spherical_occlusion,
)
from src.xai.metrics import evaluate_faithfulness_and_diagnostics
from src.xai.superpoints import segment_superpoints
from src.xai.targets import build_baseline_prediction
from src.xai.types import (
    BaselinePrediction,
    FaithfulnessResult,
    MethodAttribution,
    PointCloudSample,
    XaiConfig,
)


def _sample_rng(base_seed: int, sample_id: str, salt: str) -> np.random.Generator:
    digest = hashlib.sha256(f"{base_seed}:{sample_id}:{salt}".encode("utf-8")).digest()
    seed_int = int.from_bytes(digest[:8], "little")
    return np.random.default_rng(seed_int)


def explain_sample(
    sample: PointCloudSample,
    adapter: ModelAdapter,
    classes: tuple[str, ...],
    cfg: XaiConfig,
    ref_csv_row: dict[str, str] | None = None,
    empty_logits: np.ndarray | None = None,
) -> tuple[
    BaselinePrediction,
    list[tuple[str, dict[str, MethodAttribution], dict[str, FaithfulnessResult]]],
]:
    """Run all 4 perturbation XAI methods + faithfulness diagnostics on one sample.

    Automatically explains ``pred`` for every sample and additionally ``true``
    whenever misclassified (reusing batched perturbation logits with zero extra
    forward passes across the 4 methods).
    """
    base_logits = adapter.predict_single(sample)
    baseline = build_baseline_prediction(
        base_logits,
        classes=classes,
        true_class=sample.true_class,
        ref_csv_row=ref_csv_row,
    )
    if empty_logits is None:
        empty_logits = adapter.predict_empty()

    targets: list[tuple[str, int]] = [("pred", baseline.pred_idx)]
    if baseline.is_misclassified:
        targets.append(("true", baseline.true_idx))

    # Deterministic 3D superpoints shared by PointLIME and PointKernelSHAP
    sp_ids, k = segment_superpoints(
        sample.coords_angstrom,
        k_min=cfg.sp_k_min,
        k_max=cfg.sp_k_max,
        target_pts_per_sp=cfg.sp_target_pts,
    )

    rise_res = explain_rise_occam(
        sample, adapter, targets, cfg, _sample_rng(cfg.seed, sample.sample_id, "rise")
    )
    occ_res = explain_spherical_occlusion(sample, adapter, baseline, targets, cfg)
    lime_res = explain_point_lime(
        sample, adapter, sp_ids, k, targets, cfg, _sample_rng(cfg.seed, sample.sample_id, "lime")
    )
    shap_res = explain_point_kernelshap(
        sample,
        adapter,
        baseline,
        empty_logits,
        sp_ids,
        k,
        targets,
        cfg,
        _sample_rng(cfg.seed, sample.sample_id, "kernelshap"),
    )

    target_outputs: list[
        tuple[str, dict[str, MethodAttribution], dict[str, FaithfulnessResult]]
    ] = []
    for target_kind, class_idx in targets:
        attrs_map = {
            "rise": rise_res[target_kind],
            "occlusion": occ_res[target_kind],
            "lime": lime_res[target_kind],
            "kernelshap": shap_res[target_kind],
        }
        faith_map = evaluate_faithfulness_and_diagnostics(
            sample=sample,
            adapter=adapter,
            baseline=baseline,
            empty_logits=empty_logits,
            classes=classes,
            attributions_by_method=attrs_map,
            target_kind=target_kind,
            target_class_idx=class_idx,
            cfg=cfg,
        )
        target_outputs.append((target_kind, attrs_map, faith_map))

    return baseline, target_outputs


def select_curated_samples(
    predictions_dir: Path,
    catalog: DatasetCatalog,
    n_samples: int = 30,
    objective: str = "val_acc",
    seed: int = 42,
) -> list[str]:
    """Select a diverse, deterministic, stratified verification subset of test ligands.

    Balances:
    - Model disagreements (MinkLoc vs Spectral)
    - Dataset disagreements (UP vs TU/TP)
    - Hard misclassified ligands (all models wrong)
    - Small-cloud TU ligands (<500 points, exercising adaptive keep-ratio)
    - High-confidence correct ligands across chemically diverse classes (ATP/GTP/NAD/CLR/LMT/NAG/ions)
    """
    preds = load_predictions_catalog(predictions_dir, objective_filter=objective)
    if not preds.sample_ids:
        preds = load_predictions_catalog(predictions_dir, objective_filter=None)

    rng = np.random.default_rng(seed)
    core_models = ("MinkLoc", "spectral-2k")
    all_sids = [
        sid
        for sid in preds.sample_ids
        if all(
            catalog.resolve_path(sid, ck) is not None
            for ck in ("thresholded_uniform", "thresholded_probabilistic", "unthresholded_probabilistic")
        )
    ]
    all_set = set(all_sids)

    chosen: list[str] = []
    chosen_set: set[str] = set()
    used_classes: dict[str, int] = {}

    def _pick_from(candidates: list[str], quota: int, max_per_class: int = 2) -> None:
        if quota <= 0 or not candidates:
            return
        pool = [sid for sid in candidates if sid in all_set and sid not in chosen_set]
        if not pool:
            return
        rng.shuffle(pool)
        added = 0
        # First pass: enforce class diversity
        for sid in pool:
            cls_name = preds.true_classes.get(sid, "")
            if used_classes.get(cls_name, 0) >= max_per_class:
                continue
            chosen.append(sid)
            chosen_set.add(sid)
            used_classes[cls_name] = used_classes.get(cls_name, 0) + 1
            added += 1
            if added >= quota or len(chosen) >= n_samples:
                return
        # Second pass: relax class cap if needed
        for sid in pool:
            if sid in chosen_set:
                continue
            chosen.append(sid)
            chosen_set.add(sid)
            added += 1
            if added >= quota or len(chosen) >= n_samples:
                return

    # 1. Model disagreement on UP / TU (MinkLoc vs Spectral)
    model_dis = sorted(preds.filter_samples(objective=objective, preset="model_disagreement", models=core_models))
    _pick_from(model_dis, max(1, round(n_samples * 0.27)))

    # 2. Dataset disagreement (same model right on UP, wrong on TU/TP)
    ds_dis = sorted(preds.filter_samples(objective=objective, preset="dataset_disagreement", models=core_models))
    _pick_from(ds_dis, max(1, round(n_samples * 0.23)))

    # 3. Hardest misclassified ligands (both models wrong)
    all_wrong = sorted(preds.filter_samples(objective=objective, preset="all_wrong", models=core_models))
    _pick_from(all_wrong, max(1, round(n_samples * 0.17)))

    # 4. Small-cloud TU samples (< 500 points) to verify adaptive keep-ratio & small-cloud flag
    small_candidates: list[str] = []
    probe_pool = list(all_sids)
    rng.shuffle(probe_pool)
    for sid in probe_pool[:600]:
        if sid in chosen_set:
            continue
        p = catalog.resolve_path(sid, "thresholded_uniform")
        if p is not None and p.exists():
            try:
                with np.load(p) as z:
                    n_pts = int(np.count_nonzero(z["values"] > 0))
                if n_pts < 500:
                    small_candidates.append(sid)
                    if len(small_candidates) >= 25:
                        break
            except Exception:
                continue
    _pick_from(small_candidates, max(1, round(n_samples * 0.13)))

    # 5. All-correct well-known diverse ligands (ATP, GTP, ADP, NAD, CLR, LMT, NAG, etc.)
    all_correct = sorted(preds.filter_samples(objective=objective, preset="all_correct", models=core_models))
    preferred_classes = {"ATP", "GTP", "ADP", "NAD", "NAI", "FAD", "CLR", "LMT", "NAG", "HEM", "MG", "ZN"}
    pref_correct = [sid for sid in all_correct if preds.true_classes.get(sid) in preferred_classes]
    _pick_from(pref_correct, max(1, n_samples - len(chosen)), max_per_class=1)
    _pick_from(all_correct, max(0, n_samples - len(chosen)), max_per_class=2)
    _pick_from(all_sids, max(0, n_samples - len(chosen)), max_per_class=3)

    return chosen[:n_samples]
