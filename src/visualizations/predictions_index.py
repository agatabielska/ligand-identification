"""Loader and disagreement-filter engine for model prediction CSVs in checkpoint_predictions/."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PREDICTIONS_DIR = REPO_ROOT / "checkpoint_predictions"

REQUIRED_COLUMNS = {
    "sample_identifier",
    "true_class",
    "predicted_class",
    "model_certainty",
    "true_class_rank",
}

BASE_NAME = re.compile(
    r"^final-hpo-(?P<model>minkloc|radialCNN|spectral)-"
    r"(?P<dataset>UP|TP|TU)(?:-(?P<objective>min_val_loss))?\.csv$"
)
POINT_COUNT_NAME = re.compile(
    r"^final-hpo_2000-spectral-UP_(?P<points>\d+k)"
    r"(?:-(?P<objective>min_val_loss))?\.csv$"
)

DATASET_ORDER = {"TU": 0, "TP": 1, "UP": 2}
MODEL_ORDER = {
    "MinkLoc": 0,
    "radialCNN": 1,
    "spectral-2k": 2,
    "spectral-4k": 3,
    "spectral-10k": 4,
    "spectral-25k": 5,
}
DATASET_FULL_NAMES = {
    "TU": "Thresholded Uniform (TU)",
    "TP": "Thresholded Probabilistic (TP)",
    "UP": "Unthresholded Probabilistic (UP)",
}


@dataclass(frozen=True)
class RunMeta:
    run_id: str  # e.g. "MinkLoc | UP | val_acc"
    model: str
    dataset: str  # "TU", "TP", "UP"
    objective: str  # "val_acc" or "min_val_loss"
    filename: str
    path: Path

    @property
    def short_label(self) -> str:
        return f"{self.model} ({self.dataset})"


def describe_prediction_file(path: Path) -> RunMeta | None:
    """Parse a checkpoint prediction CSV filename into structured run metadata."""
    match = BASE_NAME.fullmatch(path.name)
    if match:
        raw_model = match.group("model")
        model = {"spectral": "spectral-2k", "minkloc": "MinkLoc"}.get(raw_model, raw_model)
        dataset = match.group("dataset")
        objective = "min_val_loss" if match.group("objective") else "val_acc"
        run_id = f"{model} | {dataset} | {objective}"
        return RunMeta(run_id, model, dataset, objective, path.name, path)

    match = POINT_COUNT_NAME.fullmatch(path.name)
    if match:
        model = f"spectral-{match.group('points')}"
        dataset = "UP"
        objective = "min_val_loss" if match.group("objective") else "val_acc"
        run_id = f"{model} | {dataset} | {objective}"
        return RunMeta(run_id, model, dataset, objective, path.name, path)

    return None


class PredictionsCatalog:
    """Fast indexed lookup and filtering over all model evaluation CSVs."""

    def __init__(
        self,
        runs: list[RunMeta],
        sample_ids: list[str],
        true_classes: dict[str, str],
        records: dict[str, dict[str, tuple[str, float, int, bool]]],
    ) -> None:
        self.runs = runs
        self.run_by_id: dict[str, RunMeta] = {r.run_id: r for r in runs}
        self.sample_ids = sample_ids
        self.sample_id_set = set(sample_ids)
        self.sample_to_idx = {sid: i for i, sid in enumerate(sample_ids)}
        self.true_classes = true_classes
        # records[run_id][sample_id] = (predicted_class, certainty, true_class_rank, is_correct)
        self.records = records

        # Precompute fast boolean correctness matrices per run_id aligned to self.sample_ids
        self._correct_vec: dict[str, np.ndarray] = {}
        self._present_vec: dict[str, np.ndarray] = {}
        n = len(sample_ids)
        for run in runs:
            corr = np.zeros(n, dtype=bool)
            pres = np.zeros(n, dtype=bool)
            rmap = records[run.run_id]
            for sid, (_, _, _, ok) in rmap.items():
                idx = self.sample_to_idx[sid]
                pres[idx] = True
                corr[idx] = ok
            self._correct_vec[run.run_id] = corr
            self._present_vec[run.run_id] = pres

    @property
    def available_objectives(self) -> list[str]:
        return sorted({r.objective for r in self.runs}, key=lambda x: 0 if x == "min_val_loss" else 1)

    @property
    def available_models(self) -> list[str]:
        return sorted({r.model for r in self.runs}, key=lambda m: (MODEL_ORDER.get(m, 99), m))

    @property
    def available_datasets(self) -> list[str]:
        return sorted({r.dataset for r in self.runs}, key=lambda d: DATASET_ORDER.get(d, 99))

    def runs_for(
        self,
        objective: str | None = None,
        models: Iterable[str] | None = None,
        datasets: Iterable[str] | None = None,
    ) -> list[RunMeta]:
        model_set = set(models) if models is not None else None
        dataset_set = set(datasets) if datasets is not None else None
        out = []
        for r in self.runs:
            if objective and r.objective != objective:
                continue
            if model_set is not None and r.model not in model_set:
                continue
            if dataset_set is not None and r.dataset not in dataset_set:
                continue
            out.append(r)
        return out

    def filter_samples(
        self,
        objective: str = "min_val_loss",
        preset: str = "all",
        run_a_id: str | None = None,
        run_b_id: str | None = None,
        models: Iterable[str] | None = None,
        datasets: Iterable[str] | None = None,
    ) -> set[str]:
        """Return subset of evaluated test sample_ids matching a performance/disagreement filter."""
        if not self.sample_ids:
            return set()
        n = len(self.sample_ids)
        selected_runs = self.runs_for(objective=objective, models=models, datasets=datasets)

        if preset == "all" or not selected_runs:
            return set(self.sample_ids)

        if preset == "a_correct_b_wrong":
            if run_a_id not in self._correct_vec or run_b_id not in self._correct_vec:
                return set(self.sample_ids)
            mask = (
                self._present_vec[run_a_id]
                & self._correct_vec[run_a_id]
                & self._present_vec[run_b_id]
                & (~self._correct_vec[run_b_id])
            )
            return {self.sample_ids[i] for i in np.flatnonzero(mask)}

        if preset == "dataset_disagreement":
            # Same model gets it right on one dataset and wrong on another
            by_model: dict[str, list[RunMeta]] = {}
            for r in selected_runs:
                by_model.setdefault(r.model, []).append(r)
            mask = np.zeros(n, dtype=bool)
            for m_runs in by_model.values():
                if len(m_runs) < 2:
                    continue
                any_c = np.zeros(n, dtype=bool)
                any_w = np.zeros(n, dtype=bool)
                for r in m_runs:
                    p = self._present_vec[r.run_id]
                    c = self._correct_vec[r.run_id]
                    any_c |= p & c
                    any_w |= p & (~c)
                mask |= any_c & any_w
            return {self.sample_ids[i] for i in np.flatnonzero(mask)}

        if preset == "model_disagreement":
            # On the same dataset, one model gets it right and another model gets it wrong
            by_dataset: dict[str, list[RunMeta]] = {}
            for r in selected_runs:
                by_dataset.setdefault(r.dataset, []).append(r)
            mask = np.zeros(n, dtype=bool)
            for d_runs in by_dataset.values():
                if len(d_runs) < 2:
                    continue
                any_c = np.zeros(n, dtype=bool)
                any_w = np.zeros(n, dtype=bool)
                for r in d_runs:
                    p = self._present_vec[r.run_id]
                    c = self._correct_vec[r.run_id]
                    any_c |= p & c
                    any_w |= p & (~c)
                mask |= any_c & any_w
            return {self.sample_ids[i] for i in np.flatnonzero(mask)}

        # Aggregate presets across selected_runs
        corr_stack = np.vstack([self._correct_vec[r.run_id] for r in selected_runs])
        pres_stack = np.vstack([self._present_vec[r.run_id] for r in selected_runs])
        any_pres = pres_stack.any(axis=0)

        if preset == "all_wrong":
            mask = any_pres & (~(corr_stack & pres_stack).any(axis=0))
        elif preset == "all_correct":
            mask = any_pres & ((corr_stack | (~pres_stack)).all(axis=0))
        elif preset == "any_wrong":
            mask = ((~corr_stack) & pres_stack).any(axis=0)
        elif preset == "any_disagreement":
            any_c = (corr_stack & pres_stack).any(axis=0)
            any_w = ((~corr_stack) & pres_stack).any(axis=0)
            mask = any_c & any_w
        else:
            return set(self.sample_ids)

        return {self.sample_ids[i] for i in np.flatnonzero(mask)}

    def get_sample_rows(
        self, sample_id: str, objective: str | None = None
    ) -> pd.DataFrame:
        """Return tidy DataFrame of all model predictions for a single ligand."""
        rows = []
        true_cls = self.true_classes.get(sample_id, "")
        for run in self.runs_for(objective=objective):
            rec = self.records[run.run_id].get(sample_id)
            if rec is None:
                continue
            pred_cls, cert, rank, ok = rec
            rows.append(
                {
                    "Model": run.model,
                    "Dataset": run.dataset,
                    "Objective": run.objective,
                    "True Class": true_cls,
                    "Predicted": pred_cls,
                    "Correct": ok,
                    "Certainty": cert,
                    "True Rank": rank,
                }
            )
        return pd.DataFrame(rows)

    def get_sample_matrix(
        self, sample_id: str, objective: str = "min_val_loss"
    ) -> pd.DataFrame:
        """Return a readable Model × Dataset matrix for one ligand."""
        df = self.get_sample_rows(sample_id, objective=objective)
        if df.empty:
            return pd.DataFrame()
        df["Cell"] = df.apply(
            lambda r: f"{'✓' if r['Correct'] else '✗'} {r['Predicted']} ({r['Certainty']*100:.0f}%, #{r['True Rank']})",
            axis=1,
        )
        piv = df.pivot(index="Model", columns="Dataset", values="Cell")
        col_order = [d for d in ("TU", "TP", "UP") if d in piv.columns]
        row_order = sorted(piv.index, key=lambda m: (MODEL_ORDER.get(m, 99), m))
        return piv.reindex(index=row_order, columns=col_order).fillna("—")

    def get_dataset_badges(
        self, sample_id: str, objective: str = "min_val_loss"
    ) -> dict[str, dict]:
        """Return concise per-dataset summary (TU/TP/UP) for optional 5-view tile badges."""
        if sample_id not in self.sample_id_set:
            return {}
        badges: dict[str, dict] = {}
        for ds in ("TU", "TP", "UP"):
            runs = self.runs_for(objective=objective, datasets=[ds])
            # Core 3 models for clean headline badge, plus all models detail
            total = 0
            correct = 0
            details = []
            for r in runs:
                rec = self.records[r.run_id].get(sample_id)
                if rec is None:
                    continue
                pred_cls, cert, rank, ok = rec
                total += 1
                if ok:
                    correct += 1
                details.append(f"{r.model}: {'✓' if ok else '✗'} {pred_cls} ({cert*100:.0f}%)")
            if total:
                badges[ds] = {
                    "correct": correct,
                    "total": total,
                    "text": f"{correct}/{total} ✓",
                    "status": "good" if correct == total else ("bad" if correct == 0 else "mixed"),
                    "details": details,
                }
        return badges

    @property
    def available_classes(self) -> list[str]:
        return sorted(set(self.true_classes.values()))

    def get_class_summary(
        self,
        class_name: str,
        objective: str = "min_val_loss",
        datasets: Iterable[str] | None = None,
    ) -> dict:
        """Compute per-run accuracy, mean rank, all confusions, and per-error records for one class."""
        class_sids = [sid for sid in self.sample_ids if self.true_classes.get(sid) == class_name]
        obj_runs = self.runs_for(objective=objective, datasets=datasets)
        per_run_rows = []
        confusion_counts: dict[str, int] = {}
        errors_by_predicted: dict[str, list[dict]] = {}
        total_errors = 0
        sample_correct_sum: dict[str, int] = {sid: 0 for sid in class_sids}
        sample_run_cnt: dict[str, int] = {sid: 0 for sid in class_sids}

        for r in obj_runs:
            rmap = self.records[r.run_id]
            n_tot = 0
            n_ok = 0
            ranks: list[int] = []
            certs: list[float] = []
            for sid in class_sids:
                rec = rmap.get(sid)
                if rec is None:
                    continue
                pred_cls, cert, rank, ok = rec
                n_tot += 1
                sample_run_cnt[sid] += 1
                ranks.append(rank)
                certs.append(cert)
                if ok:
                    n_ok += 1
                    sample_correct_sum[sid] += 1
                else:
                    total_errors += 1
                    confusion_counts[pred_cls] = confusion_counts.get(pred_cls, 0) + 1
                    errors_by_predicted.setdefault(pred_cls, []).append(
                        {
                            "sample_id": sid,
                            "model": r.model,
                            "dataset": r.dataset,
                            "predicted_class": pred_cls,
                            "certainty": cert,
                            "true_rank": rank,
                        }
                    )
            if n_tot:
                per_run_rows.append(
                    {
                        "Model": r.model,
                        "Dataset": r.dataset,
                        "Accuracy (%)": round(100.0 * n_ok / n_tot, 1),
                        "Correct / Total": f"{n_ok} / {n_tot}",
                        "Mean True Rank": round(float(np.mean(ranks)), 2),
                        "Mean Certainty (%)": round(100.0 * float(np.mean(certs)), 1),
                    }
                )

        for err_list in errors_by_predicted.values():
            err_list.sort(key=lambda d: (-d["certainty"], -d["true_rank"], d["sample_id"]))

        top_confusions = [
            {
                "Confused As": cls,
                "Error Count": cnt,
                "Share of Errors (%)": round(100.0 * cnt / max(total_errors, 1), 1),
            }
            for cls, cnt in sorted(confusion_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        ]

        sample_acc = {
            sid: (sample_correct_sum[sid] / sample_run_cnt[sid] if sample_run_cnt[sid] else 0.0)
            for sid in class_sids
        }
        return {
            "class_name": class_name,
            "sample_ids": class_sids,
            "per_run_df": pd.DataFrame(per_run_rows),
            "top_confusions_df": pd.DataFrame(top_confusions),
            "errors_by_predicted": errors_by_predicted,
            "sample_accuracy": sample_acc,
            "total_errors": total_errors,
        }


def load_predictions_catalog(
    predictions_dir: Path = DEFAULT_PREDICTIONS_DIR,
    objective_filter: str | None = "min_val_loss",
) -> PredictionsCatalog:
    """Load valid model prediction CSVs from checkpoint_predictions/.

    Defaults to ``objective_filter="min_val_loss"`` so all UI prediction tables
    and comparisons strictly use validation-loss minimized results. Pass
    ``objective_filter=None`` to load both objectives.
    """
    runs: list[RunMeta] = []
    if predictions_dir.exists():
        for csv_path in sorted(predictions_dir.glob("*.csv")):
            meta = describe_prediction_file(csv_path)
            if meta is not None:
                if objective_filter is not None and meta.objective != objective_filter:
                    continue
                runs.append(meta)

    runs.sort(
        key=lambda r: (
            0 if r.objective == "min_val_loss" else 1,
            DATASET_ORDER.get(r.dataset, 99),
            MODEL_ORDER.get(r.model, 99),
            r.model,
        )
    )

    true_classes: dict[str, str] = {}
    records: dict[str, dict[str, tuple[str, float, int, bool]]] = {}
    all_sample_ids: set[str] = set()

    for run in runs:
        run_map: dict[str, tuple[str, float, int, bool]] = {}
        with run.path.open(newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or not REQUIRED_COLUMNS.issubset(reader.fieldnames):
                continue
            for row in reader:
                sid = row["sample_identifier"].strip()
                if not sid:
                    continue
                t_cls = row["true_class"].strip()
                p_cls = row["predicted_class"].strip()
                cert = float(row["model_certainty"])
                rank = int(row["true_class_rank"])
                ok = t_cls == p_cls
                run_map[sid] = (p_cls, cert, rank, ok)
                all_sample_ids.add(sid)
                if sid not in true_classes:
                    true_classes[sid] = t_cls
        records[run.run_id] = run_map

    return PredictionsCatalog(
        runs=runs,
        sample_ids=sorted(all_sample_ids),
        true_classes=true_classes,
        records=records,
    )
