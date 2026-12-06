"""Consolidated CSR float16 memory-mapped storage for precomputed 3D XAI maps."""

from __future__ import annotations

import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.xai import CURVE_STEPS, METHODS
from src.xai.types import BaselinePrediction, FaithfulnessResult, MethodAttribution

STORAGE_SCHEMA_VERSION = 1

METRICS_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "target_kind",
    "model",
    "dataset",
    "objective",
    "method",
    "n_points",
    "true_class",
    "pred_class",
    "target_class",
    "is_misclassified",
    "pred_prob",
    "true_rank",
    "baseline_margin",
    "empty_margin",
    "empty_pred_class",
    "deletion_auc",
    "insertion_auc",
    "ins_del_gap",
    "norm_deletion_auc",
    "norm_insertion_auc",
    "pert_margin_range",
    "score_std",
    "surrogate_r2",
    "is_small_cloud",
    "is_flat_attribution",
    "is_default_prediction",
    "eval_mismatch",
    "csv_prob_diff",
)


def store_dir_for(output_root: Path, model: str, dataset: str) -> Path:
    return output_root / f"{model}_{dataset}"


class XaiStoreWriter:
    """Append-only, crash-safe, resumable writer for consolidated float16 XAI stores."""

    def __init__(
        self,
        store_dir: Path,
        model: str,
        dataset: str,
        objective: str,
        checkpoint_path: Path,
        classes: tuple[str, ...],
        config_dict: dict[str, Any],
        curve_steps: int = CURVE_STEPS,
        resume: bool = True,
    ) -> None:
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.model = model
        self.dataset = dataset
        self.objective = objective
        self.checkpoint_path = str(checkpoint_path)
        self.classes = list(classes)
        self.config_dict = dict(config_dict)
        self.curve_steps = int(curve_steps)

        self.attr_path = self.store_dir / "attributions.f16"
        self.offsets_path = self.store_dir / "offsets.i64"
        self.curves_path = self.store_dir / "curves.f16"
        self.metrics_path = self.store_dir / "metrics.csv"
        self.manifest_path = self.store_dir / "manifest.json"

        self.row_keys: list[str] = []
        self.completed_samples: set[str] = set()
        self.offsets: list[int] = [0]
        self.total_points: int = 0
        self.n_rows: int = 0

        resumed = False
        if resume and self.manifest_path.is_file() and self.offsets_path.is_file():
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if (
                manifest.get("schema_version") == STORAGE_SCHEMA_VERSION
                and manifest.get("model") == model
                and manifest.get("dataset") == dataset
                and manifest.get("objective") == objective
                and int(manifest.get("curve_steps", CURVE_STEPS)) == self.curve_steps
            ):
                self.row_keys = list(manifest.get("row_keys", []))
                self.completed_samples = set(manifest.get("completed_sample_ids", []))
                self.n_rows = len(self.row_keys)
                off_arr = np.fromfile(self.offsets_path, dtype="<i8")
                if len(off_arr) == self.n_rows + 1:
                    self.offsets = [int(v) for v in off_arr]
                    self.total_points = int(off_arr[-1])
                    resumed = True

        n_methods = len(METHODS)
        if resumed:
            # Truncate binary files to exact committed sizes in case a previous run aborted mid-chunk
            expected_attr_bytes = self.total_points * n_methods * 2
            expected_curve_bytes = self.n_rows * n_methods * 2 * self.curve_steps * 2
            self._attr_fh = self.attr_path.open("r+b")
            self._attr_fh.truncate(expected_attr_bytes)
            self._attr_fh.seek(expected_attr_bytes)

            self._curves_fh = self.curves_path.open("r+b")
            self._curves_fh.truncate(expected_curve_bytes)
            self._curves_fh.seek(expected_curve_bytes)

            # Rebuild metrics.csv to exact committed rows if needed
            if self.metrics_path.is_file():
                valid_pairs = set()
                for rk in self.row_keys:
                    sid, tk = rk.rsplit(":", 1)
                    valid_pairs.add((sid, tk))
                kept_rows = []
                with self.metrics_path.open(newline="", encoding="utf-8") as mf:
                    reader = csv.DictReader(mf)
                    for row in reader:
                        if (row["sample_id"], row["target_kind"]) in valid_pairs:
                            kept_rows.append(row)
                with self.metrics_path.open("w", newline="", encoding="utf-8") as mf:
                    w = csv.DictWriter(mf, fieldnames=METRICS_COLUMNS)
                    w.writeheader()
                    w.writerows(kept_rows)
                self._metrics_fh = self.metrics_path.open("a", newline="", encoding="utf-8")
                self._metrics_writer = csv.DictWriter(self._metrics_fh, fieldnames=METRICS_COLUMNS)
            else:
                self._metrics_fh = self.metrics_path.open("w", newline="", encoding="utf-8")
                self._metrics_writer = csv.DictWriter(self._metrics_fh, fieldnames=METRICS_COLUMNS)
                self._metrics_writer.writeheader()
        else:
            self.row_keys = []
            self.completed_samples = set()
            self.offsets = [0]
            self.total_points = 0
            self.n_rows = 0
            self._attr_fh = self.attr_path.open("wb")
            self._curves_fh = self.curves_path.open("wb")
            self._metrics_fh = self.metrics_path.open("w", newline="", encoding="utf-8")
            self._metrics_writer = csv.DictWriter(self._metrics_fh, fieldnames=METRICS_COLUMNS)
            self._metrics_writer.writeheader()

    def is_sample_done(self, sample_id: str) -> bool:
        return sample_id in self.completed_samples

    def append_sample(
        self,
        sample_id: str,
        n_points: int,
        baseline: BaselinePrediction,
        target_results: list[
            tuple[str, dict[str, MethodAttribution], dict[str, FaithfulnessResult]]
        ],
    ) -> None:
        """Append all target rows (``pred`` and optionally ``true``) for one sample."""
        n_methods = len(METHODS)
        for target_kind, attrs_map, faith_map in target_results:
            # Stack (N, 4) float16 attributions
            attr_mat = np.zeros((n_points, n_methods), dtype=np.float16)
            curve_arr = np.zeros((n_methods, 2, self.curve_steps), dtype=np.float16)

            for m_idx, method in enumerate(METHODS):
                attr = attrs_map[method]
                faith = faith_map[method]
                if n_points > 0:
                    attr_mat[:, m_idx] = np.clip(attr.scores, -65000.0, 65000.0).astype(np.float16)
                curve_arr[m_idx, 0, :] = np.clip(faith.del_curve, -65000.0, 65000.0).astype(np.float16)
                curve_arr[m_idx, 1, :] = np.clip(faith.ins_curve, -65000.0, 65000.0).astype(np.float16)

                self._metrics_writer.writerow(
                    {
                        "sample_id": sample_id,
                        "target_kind": target_kind,
                        "model": self.model,
                        "dataset": self.dataset,
                        "objective": self.objective,
                        "method": method,
                        "n_points": n_points,
                        "true_class": baseline.true_class,
                        "pred_class": baseline.pred_class,
                        "target_class": faith.target_class,
                        "is_misclassified": baseline.is_misclassified,
                        "pred_prob": round(baseline.pred_prob, 6),
                        "true_rank": baseline.true_rank,
                        "baseline_margin": round(faith.baseline_margin, 6),
                        "empty_margin": round(faith.empty_margin, 6),
                        "empty_pred_class": faith.empty_pred_class,
                        "deletion_auc": round(faith.deletion_auc, 6),
                        "insertion_auc": round(faith.insertion_auc, 6),
                        "ins_del_gap": round(faith.ins_del_gap, 6),
                        "norm_deletion_auc": (
                            "" if np.isnan(faith.norm_deletion_auc) else round(faith.norm_deletion_auc, 6)
                        ),
                        "norm_insertion_auc": (
                            "" if np.isnan(faith.norm_insertion_auc) else round(faith.norm_insertion_auc, 6)
                        ),
                        "pert_margin_range": round(faith.pert_margin_range, 6),
                        "score_std": round(faith.score_std, 6),
                        "surrogate_r2": (
                            "" if np.isnan(faith.surrogate_r2) else round(faith.surrogate_r2, 6)
                        ),
                        "is_small_cloud": faith.is_small_cloud,
                        "is_flat_attribution": faith.is_flat_attribution,
                        "is_default_prediction": faith.is_default_prediction,
                        "eval_mismatch": baseline.eval_mismatch,
                        "csv_prob_diff": round(baseline.csv_prob_diff, 6),
                    }
                )

            self._attr_fh.write(np.ascontiguousarray(attr_mat, dtype="<f2").tobytes())
            self._curves_fh.write(np.ascontiguousarray(curve_arr, dtype="<f2").tobytes())

            self.total_points += n_points
            self.offsets.append(self.total_points)
            self.row_keys.append(f"{sample_id}:{target_kind}")
            self.n_rows += 1

        self.completed_samples.add(sample_id)

    def flush(self) -> None:
        self._attr_fh.flush()
        self._curves_fh.flush()
        self._metrics_fh.flush()

        off_tmp = self.store_dir / "offsets.i64.tmp"
        np.ascontiguousarray(self.offsets, dtype="<i8").tofile(off_tmp)
        os.replace(off_tmp, self.offsets_path)

        manifest = {
            "schema_version": STORAGE_SCHEMA_VERSION,
            "model": self.model,
            "dataset": self.dataset,
            "objective": self.objective,
            "checkpoint_path": self.checkpoint_path,
            "methods": list(METHODS),
            "curve_steps": self.curve_steps,
            "classes": self.classes,
            "config": self.config_dict,
            "n_rows": self.n_rows,
            "total_points": self.total_points,
            "row_keys": self.row_keys,
            "completed_sample_ids": sorted(self.completed_samples),
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        man_tmp = self.store_dir / "manifest.json.tmp"
        man_tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        os.replace(man_tmp, self.manifest_path)

    def close(self) -> None:
        self.flush()
        self._attr_fh.close()
        self._curves_fh.close()
        self._metrics_fh.close()


class XaiStoreReader:
    """Read-only zero-copy memmap reader for one ``xai_maps/<model>_<dataset>/`` store."""

    def __init__(self, store_dir: Path) -> None:
        self.store_dir = Path(store_dir)
        manifest_path = self.store_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing XAI manifest: {manifest_path}")

        self.manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.model: str = self.manifest["model"]
        self.dataset: str = self.manifest["dataset"]
        self.objective: str = self.manifest.get("objective", "val_acc")
        self.checkpoint_path: str = self.manifest.get("checkpoint_path", "")
        self.methods: tuple[str, ...] = tuple(self.manifest.get("methods", METHODS))
        self.method_to_idx: dict[str, int] = {m: i for i, m in enumerate(self.methods)}
        self.curve_steps: int = int(self.manifest.get("curve_steps", CURVE_STEPS))
        self.n_rows: int = int(self.manifest.get("n_rows", 0))
        self.total_points: int = int(self.manifest.get("total_points", 0))

        self.row_keys: list[str] = list(self.manifest.get("row_keys", []))
        self.row_key_to_idx: dict[str, int] = {rk: i for i, rk in enumerate(self.row_keys)}
        self.sample_ids: list[str] = sorted(self.manifest.get("completed_sample_ids", []))
        self.sample_id_set: set[str] = set(self.sample_ids)

        self.offsets: np.ndarray = np.fromfile(self.store_dir / "offsets.i64", dtype="<i8")
        n_m = len(self.methods)
        if self.total_points > 0:
            self._attr_mm: np.ndarray | None = np.memmap(
                self.store_dir / "attributions.f16",
                dtype="<f2",
                mode="r",
                shape=(self.total_points, n_m),
            )
        else:
            self._attr_mm = None

        if self.n_rows > 0:
            self._curves_mm: np.ndarray | None = np.memmap(
                self.store_dir / "curves.f16",
                dtype="<f2",
                mode="r",
                shape=(self.n_rows, n_m, 2, self.curve_steps),
            )
        else:
            self._curves_mm = None

        metrics_path = self.store_dir / "metrics.csv"
        if metrics_path.is_file():
            self.metrics_df = pd.read_csv(metrics_path)
        else:
            self.metrics_df = pd.DataFrame(columns=list(METRICS_COLUMNS))

        # Fast index: (sample_id, target_kind, method) -> metrics dict
        self._metrics_lookup: dict[tuple[str, str, str], dict[str, Any]] = {}
        if not self.metrics_df.empty:
            for rec in self.metrics_df.to_dict(orient="records"):
                key = (str(rec["sample_id"]), str(rec["target_kind"]), str(rec["method"]))
                self._metrics_lookup[key] = rec

    def has_sample(self, sample_id: str) -> bool:
        return sample_id in self.sample_id_set

    def available_targets(self, sample_id: str) -> list[str]:
        out = []
        for tk in ("pred", "true"):
            if f"{sample_id}:{tk}" in self.row_key_to_idx:
                out.append(tk)
        return out

    def get_scores(
        self,
        sample_id: str,
        method: str,
        target_kind: str = "pred",
    ) -> np.ndarray | None:
        r_idx = self.row_key_to_idx.get(f"{sample_id}:{target_kind}")
        m_idx = self.method_to_idx.get(method)
        if r_idx is None or m_idx is None or self._attr_mm is None:
            return None
        s = int(self.offsets[r_idx])
        e = int(self.offsets[r_idx + 1])
        return np.array(self._attr_mm[s:e, m_idx], dtype=np.float32, copy=True)

    def get_curves(
        self,
        sample_id: str,
        method: str,
        target_kind: str = "pred",
    ) -> tuple[np.ndarray, np.ndarray] | None:
        r_idx = self.row_key_to_idx.get(f"{sample_id}:{target_kind}")
        m_idx = self.method_to_idx.get(method)
        if r_idx is None or m_idx is None or self._curves_mm is None:
            return None
        del_c = np.array(self._curves_mm[r_idx, m_idx, 0, :], dtype=np.float32, copy=True)
        ins_c = np.array(self._curves_mm[r_idx, m_idx, 1, :], dtype=np.float32, copy=True)
        return del_c, ins_c

    def get_metric_row(
        self,
        sample_id: str,
        method: str,
        target_kind: str = "pred",
    ) -> dict[str, Any] | None:
        return self._metrics_lookup.get((sample_id, target_kind, method))
