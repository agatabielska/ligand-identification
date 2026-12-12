"""Compare model prediction CSVs within each dataset and HPO objective."""

import argparse
import csv
import itertools
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results"
DEFAULT_INPUT_DIR = RESULTS_DIR / "checkpoint_predictions"
DEFAULT_OUTPUT_DIR = RESULTS_DIR / "prediction_analysis" / "results" / "model_comparisons"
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
MINIMUM_CLASS_SUPPORT = 5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def describe_prediction_file(path: Path) -> tuple[str, str, str] | None:
    match = BASE_NAME.fullmatch(path.name)
    if match:
        model = match.group("model")
        if model == "spectral":
            model = "spectral-2k"
        elif model == "minkloc":
            model = "MinkLoc"
        return (
            match.group("dataset"),
            "min_val_loss" if match.group("objective") else "val_acc",
            model,
        )

    match = POINT_COUNT_NAME.fullmatch(path.name)
    if match:
        return (
            "UP",
            "min_val_loss" if match.group("objective") else "val_acc",
            f"spectral-{match.group('points')}",
        )
    return None


def load_predictions(path: Path) -> dict[str, dict]:
    predictions = {}
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError(f"{path} has no CSV header")
        missing = REQUIRED_COLUMNS.difference(reader.fieldnames)
        if missing:
            raise ValueError(
                f"{path} is missing required columns: {', '.join(sorted(missing))}"
            )

        for line_number, row in enumerate(reader, start=2):
            identifier = row["sample_identifier"].strip()
            if not identifier:
                raise ValueError(f"{path}:{line_number}: empty sample identifier")
            if identifier in predictions:
                raise ValueError(f"{path}:{line_number}: duplicate sample {identifier!r}")
            try:
                certainty = float(row["model_certainty"])
                rank = int(row["true_class_rank"])
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: invalid numeric value") from error
            if not 0 <= certainty <= 1:
                raise ValueError(f"{path}:{line_number}: model_certainty must be in [0, 1]")
            if rank < 1:
                raise ValueError(f"{path}:{line_number}: true_class_rank must be positive")

            predictions[identifier] = {
                "true_class": row["true_class"].strip(),
                "predicted_class": row["predicted_class"].strip(),
                "confidence": certainty,
                "rank": rank,
            }

    if not predictions:
        raise ValueError(f"{path} contains no predictions")
    return predictions


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def check_same_test_set(
    dataset: str,
    objective: str,
    predictions_by_model: dict[str, dict[str, dict]],
) -> list[str]:
    models = sorted(predictions_by_model)
    reference_model = models[0]
    reference = predictions_by_model[reference_model]
    reference_ids = set(reference)
    for model in models[1:]:
        predictions = predictions_by_model[model]
        if set(predictions) != reference_ids:
            missing = len(reference_ids - set(predictions))
            extra = len(set(predictions) - reference_ids)
            raise ValueError(
                f"{dataset}/{objective}: {model} does not match {reference_model}'s "
                f"test samples (missing={missing}, extra={extra})"
            )
        different_labels = [
            identifier
            for identifier in reference_ids
            if predictions[identifier]["true_class"] != reference[identifier]["true_class"]
        ]
        if different_labels:
            raise ValueError(
                f"{dataset}/{objective}: true labels differ between "
                f"{reference_model} and {model} (example {different_labels[0]!r})"
            )
    return sorted(reference_ids)


def calculate_metrics(
    predictions: dict[str, dict], sample_ids: list[str]
) -> tuple[dict, list[dict]]:
    classes = sorted({predictions[sample]["true_class"] for sample in sample_ids})
    per_class = []
    for class_name in classes:
        class_ids = [
            sample for sample in sample_ids
            if predictions[sample]["true_class"] == class_name
        ]
        predicted_ids = [
            sample for sample in sample_ids
            if predictions[sample]["predicted_class"] == class_name
        ]
        correct_ids = [
            sample for sample in class_ids
            if predictions[sample]["predicted_class"] == class_name
        ]
        support = len(class_ids)
        per_class.append(
            {
                "class": class_name,
                "support": support,
                "predicted_count": len(predicted_ids),
                "recall": len(correct_ids) / support,
                "precision": (
                    len(correct_ids) / len(predicted_ids) if predicted_ids else 0.0
                ),
                "mean_true_class_rank": mean(
                    predictions[sample]["rank"] for sample in class_ids
                ),
            }
        )

    correct = [
        sample
        for sample in sample_ids
        if predictions[sample]["predicted_class"] == predictions[sample]["true_class"]
    ]
    correct_ids = set(correct)
    incorrect = [sample for sample in sample_ids if sample not in correct_ids]
    class_f1 = [
        2 * row["precision"] * row["recall"] / (row["precision"] + row["recall"])
        if row["precision"] + row["recall"]
        else 0.0
        for row in per_class
    ]
    summary = {
        "sample_count": len(sample_ids),
        "accuracy": len(correct) / len(sample_ids),
        "macro_precision": mean(row["precision"] for row in per_class),
        "macro_recall": mean(row["recall"] for row in per_class),
        "macro_f1": mean(class_f1),
        "mean_true_class_rank": mean(
            predictions[sample]["rank"] for sample in sample_ids
        ),
        "mean_confidence": mean(
            predictions[sample]["confidence"] for sample in sample_ids
        ),
        "mean_confidence_when_correct": mean(
            predictions[sample]["confidence"] for sample in correct
        ),
        "mean_confidence_when_wrong": mean(
            predictions[sample]["confidence"] for sample in incorrect
        ),
    }
    return summary, per_class


def compare_group(
    dataset: str,
    objective: str,
    paths_by_model: dict[str, Path],
    output_dir: Path,
) -> None:
    if len(paths_by_model) < 2:
        print(f"Skipping {dataset}/{objective}: fewer than two models found")
        return
    predictions_by_model = {
        model: load_predictions(path) for model, path in paths_by_model.items()
    }
    sample_ids = check_same_test_set(dataset, objective, predictions_by_model)

    metrics_by_model = {}
    classes_by_model = {}
    metric_rows = []
    class_rows = []
    class_discrepancy_rows = []
    class_discrepancies_by_pair = {}
    for model in sorted(predictions_by_model):
        summary, per_class = calculate_metrics(predictions_by_model[model], sample_ids)
        metrics_by_model[model] = summary
        classes_by_model[model] = {row["class"]: row for row in per_class}
        metric_rows.append({"model": model, "prediction_file": paths_by_model[model].name, **summary})
        class_rows.extend({"model": model, **row} for row in per_class)

    pair_rows = []
    for model_a, model_b in itertools.combinations(sorted(predictions_by_model), 2):
        pred_a, pred_b = predictions_by_model[model_a], predictions_by_model[model_b]
        a_only_correct = sum(
            pred_a[sample]["predicted_class"] == pred_a[sample]["true_class"]
            and pred_b[sample]["predicted_class"] != pred_b[sample]["true_class"]
            for sample in sample_ids
        )
        b_only_correct = sum(
            pred_b[sample]["predicted_class"] == pred_b[sample]["true_class"]
            and pred_a[sample]["predicted_class"] != pred_a[sample]["true_class"]
            for sample in sample_ids
        )
        metric_a, metric_b = metrics_by_model[model_a], metrics_by_model[model_b]
        pair_rows.append(
            {
                "model_a": model_a,
                "model_b": model_b,
                "accuracy_a": metric_a["accuracy"],
                "accuracy_b": metric_b["accuracy"],
                "accuracy_difference_a_minus_b": metric_a["accuracy"] - metric_b["accuracy"],
                "mean_rank_a": metric_a["mean_true_class_rank"],
                "mean_rank_b": metric_b["mean_true_class_rank"],
                "mean_rank_difference_a_minus_b": (
                    metric_a["mean_true_class_rank"] - metric_b["mean_true_class_rank"]
                ),
                "a_correct_b_wrong": a_only_correct,
                "b_correct_a_wrong": b_only_correct,
            }
        )
        class_discrepancies = []
        for class_name, class_a in classes_by_model[model_a].items():
            class_b = classes_by_model[model_b][class_name]
            row = {
                "model_a": model_a,
                "model_b": model_b,
                "class": class_name,
                "support": class_a["support"],
                "recall_a": class_a["recall"],
                "mean_true_class_rank_a": class_a["mean_true_class_rank"],
                "recall_b": class_b["recall"],
                "mean_true_class_rank_b": class_b["mean_true_class_rank"],
                "recall_difference_a_minus_b": class_a["recall"] - class_b["recall"],
                "mean_rank_difference_a_minus_b": (
                    class_a["mean_true_class_rank"] - class_b["mean_true_class_rank"]
                ),
            }
            class_discrepancies.append(row)
            class_discrepancy_rows.append(row)
        class_discrepancies_by_pair[(model_a, model_b)] = class_discrepancies

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(
        output_dir / "model_metrics.csv",
        [
            "model", "prediction_file", "sample_count", "accuracy",
            "macro_precision", "macro_recall", "macro_f1",
            "mean_true_class_rank", "mean_confidence",
            "mean_confidence_when_correct", "mean_confidence_when_wrong",
        ],
        metric_rows,
    )
    write_csv(
        output_dir / "per_class_metrics.csv",
        [
            "model", "class", "support", "predicted_count", "recall",
            "precision", "mean_true_class_rank",
        ],
        class_rows,
    )
    write_csv(
        output_dir / "pairwise_comparisons.csv",
        [
            "model_a", "model_b", "accuracy_a", "accuracy_b",
            "accuracy_difference_a_minus_b", "mean_rank_a", "mean_rank_b",
            "mean_rank_difference_a_minus_b", "a_correct_b_wrong",
            "b_correct_a_wrong",
        ],
        pair_rows,
    )
    write_csv(
        output_dir / "class_discrepancies.csv",
        [
            "model_a", "model_b", "class", "support",
            "recall_a", "mean_true_class_rank_a",
            "recall_b", "mean_true_class_rank_b",
            "recall_difference_a_minus_b", "mean_rank_difference_a_minus_b",
        ],
        class_discrepancy_rows,
    )

    report = [
        f"# {dataset} model comparison ({objective})",
        "",
        f"Compared {len(metric_rows)} model runs on the same {len(sample_ids):,} "
        "test samples. Accuracy is top-1 accuracy; lower mean true-class rank is better.",
        "",
        "## Overall results",
        "",
        "| Model | Accuracy | Macro recall | Macro F1 | Mean true-class rank |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in sorted(metric_rows, key=lambda row: (-row["accuracy"], row["model"])):
        report.append(
            f"| {row['model']} | {row['accuracy']:.3%} | {row['macro_recall']:.3%} "
            f"| {row['macro_f1']:.3%} | {row['mean_true_class_rank']:.3f} |"
        )

    report.extend(
        [
            "",
            "## Largest class-level gaps for every model pair",
            "",
            "Per-class accuracy is recall: correct predictions divided by the true "
            "sample count for that class. Mean rank is the average position of the "
            "true class; lower is better. Highlights require at least "
            f"{MINIMUM_CLASS_SUPPORT} samples in the class; `class_discrepancies.csv` "
            "contains every class.",
        ]
    )
    for (model_a, model_b), rows in class_discrepancies_by_pair.items():
        eligible = [
            row for row in rows if row["support"] >= MINIMUM_CLASS_SUPPORT
        ]
        a_advantages = sorted(
            eligible,
            key=lambda row: (
                -row["recall_difference_a_minus_b"],
                row["mean_rank_difference_a_minus_b"],
                -row["support"],
                row["class"],
            ),
        )[:5]
        b_advantages = sorted(
            eligible,
            key=lambda row: (
                row["recall_difference_a_minus_b"],
                -row["mean_rank_difference_a_minus_b"],
                -row["support"],
                row["class"],
            ),
        )[:5]
        report.extend(
            [
                "",
                f"### {model_a} vs {model_b}",
                "",
                f"**Classes where {model_a} has higher recall:**",
                "",
                (
                    f"| Class | N | {model_a} recall | {model_a} mean rank | "
                    f"{model_b} recall | {model_b} mean rank | Recall gap (A−B) |"
                ),
                "|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in a_advantages:
            if row["recall_difference_a_minus_b"] <= 0:
                continue
            report.append(
                f"| {row['class']} | {row['support']} "
                f"| {row['recall_a']:.1%} | {row['mean_true_class_rank_a']:.1f} "
                f"| {row['recall_b']:.1%} | {row['mean_true_class_rank_b']:.1f} "
                f"| {row['recall_difference_a_minus_b']:+.1%} |"
            )
        report.extend(
            [
                "",
                f"**Classes where {model_b} has higher recall:**",
                "",
                (
                    f"| Class | N | {model_a} recall | {model_a} mean rank | "
                    f"{model_b} recall | {model_b} mean rank | Recall gap (A−B) |"
                ),
                "|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in b_advantages:
            if row["recall_difference_a_minus_b"] >= 0:
                continue
            report.append(
                f"| {row['class']} | {row['support']} "
                f"| {row['recall_a']:.1%} | {row['mean_true_class_rank_a']:.1f} "
                f"| {row['recall_b']:.1%} | {row['mean_true_class_rank_b']:.1f} "
                f"| {row['recall_difference_a_minus_b']:+.1%} |"
            )

    report.extend(
        [
            "",
            "## Pairwise results",
            "",
            "`a_correct_b_wrong` and `b_correct_a_wrong` count samples where only that model is correct.",
            "",
            "| Model A | Model B | Accuracy A − B | Mean rank A − B | A correct, B wrong | B correct, A wrong |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in pair_rows:
        report.append(
            f"| {row['model_a']} | {row['model_b']} "
            f"| {row['accuracy_difference_a_minus_b']:+.3%} "
            f"| {row['mean_rank_difference_a_minus_b']:+.3f} "
            f"| {row['a_correct_b_wrong']} | {row['b_correct_a_wrong']} |"
        )
    report.extend(
        [
            "",
            "## Files",
            "",
            "- `model_metrics.csv`: overall model metrics.",
            "- `per_class_metrics.csv`: class metrics for every run, including rare classes.",
            "- `class_discrepancies.csv`: per-class recall and mean-rank differences for every model pair.",
            "- `pairwise_comparisons.csv`: all paired model-vs-model results.",
        ]
    )
    (output_dir / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"{dataset}/{objective}: compared {len(metric_rows)} models -> {output_dir}")


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    groups = defaultdict(dict)
    for path in sorted(input_dir.glob("*.csv")):
        description = describe_prediction_file(path)
        if description is None:
            continue
        dataset, objective, model = description
        key = (dataset, objective)
        if model in groups[key]:
            raise ValueError(f"Duplicate {dataset}/{objective} prediction for {model}")
        groups[key][model] = path

    if not groups:
        raise FileNotFoundError(f"No supported prediction CSVs found in {input_dir}")

    for dataset in ("UP", "TP", "TU"):
        for objective in ("val_acc", "min_val_loss"):
            paths = groups.get((dataset, objective))
            if paths:
                compare_group(
                    dataset,
                    objective,
                    paths,
                    output_dir / dataset / objective,
                )


if __name__ == "__main__":
    main()
