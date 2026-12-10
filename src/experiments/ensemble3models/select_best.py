"""Step 2: Rank completed Step 1 ensemble architectures by validation loss."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]


def _load_summaries(
    checkpoints_dir: Path,
    run_prefix: str | None = None,
    run_ids: list[str] | None = None,
) -> list[dict]:
    summaries: list[dict] = []
    if run_ids:
        candidates = [checkpoints_dir / rid / "head_val_summary.json" for rid in run_ids]
    else:
        candidates = sorted(checkpoints_dir.glob("*/head_val_summary.json"))

    for path in candidates:
        if not path.is_file():
            continue
        data = json.loads(path.read_text())
        rid = str(data.get("run_id") or path.parent.name)
        if run_prefix and not rid.startswith(run_prefix):
            continue
        summaries.append(data)
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoints-dir",
        type=Path,
        default=ROOT / "checkpoints",
        help="Root checkpoints directory containing <run_id>/head_val_summary.json files.",
    )
    parser.add_argument(
        "--run-prefix",
        default=None,
        help="Optional prefix filter on run_id (for example 'exp-up-').",
    )
    parser.add_argument(
        "--run-ids",
        nargs="+",
        default=None,
        help="Explicit list of run IDs to compare.",
    )
    parser.add_argument(
        "--use-zero-head",
        action="store_true",
        help="Rank by zero-head averaged val_loss instead of default-head val_loss.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write the ranked comparison table as JSON.",
    )
    args = parser.parse_args()

    summaries = _load_summaries(args.checkpoints_dir, args.run_prefix, args.run_ids)
    if not summaries:
        raise SystemExit(
            f"No head_val_summary.json files found in {args.checkpoints_dir}."
        )

    def sort_key(entry: dict) -> float:
        if args.use_zero_head:
            return float(entry.get("zero_head_val_metrics", {}).get("loss", float("inf")))
        return float(entry.get("best_val_metrics", {}).get("val_loss", float("inf")))

    ranked = sorted(summaries, key=sort_key)

    header = (
        f"{'Rank':>4}  {'Run ID':<28}  {'Experiment':<14}  "
        f"{'val_loss':>8}  {'zero_loss':>9}  {'val_acc':>7}  "
        f"{'mean_rnk':>8}  {'mic_prec':>8}  {'mac_prec':>8}  "
        f"{'brier':>7}  {'ep':>3}"
    )
    print(header)
    print("-" * len(header))

    rows_out = []
    for rank, entry in enumerate(ranked, start=1):
        m = entry.get("best_val_metrics", {})
        z = entry.get("zero_head_val_metrics", {})
        val_loss = float(m.get("val_loss", float("nan")))
        zero_loss = float(z.get("loss", float("nan")))
        val_acc = float(m.get("val_acc", float("nan")))
        mean_rank = float(m.get("val_mean_rank", float("nan")))
        micro_prec = float(m.get("val_micro_precision", float("nan")))
        macro_prec = float(m.get("val_macro_precision", float("nan")))
        brier = float(m.get("val_brier_score", float("nan")))
        best_ep = entry.get("best_epoch")
        ep_str = str(best_ep) if best_ep is not None else "-"
        print(
            f"{rank:>4}  {str(entry.get('run_id', '')):<28}  "
            f"{str(entry.get('experiment_number', '')):<14}  "
            f"{val_loss:>8.4f}  {zero_loss:>9.4f}  {val_acc:>7.4f}  "
            f"{mean_rank:>8.3f}  {micro_prec:>8.4f}  {macro_prec:>8.4f}  "
            f"{brier:>7.4f}  {ep_str:>3}"
        )
        rows_out.append(
            {
                "rank": rank,
                "run_id": entry.get("run_id"),
                "experiment_number": entry.get("experiment_number"),
                "val_loss": val_loss,
                "zero_head_val_loss": zero_loss,
                "val_acc": val_acc,
                "val_mean_rank": mean_rank,
                "val_micro_precision": micro_prec,
                "val_macro_precision": macro_prec,
                "val_brier_score": brier,
                "best_epoch": best_ep,
            }
        )

    winner = ranked[0]
    win_exp = winner.get("experiment_number") or "<experiment>"
    win_run = winner.get("run_id") or "<run_id>"
    print(f"\nBest architecture by val_loss: {win_run} ({win_exp})")
    print("Next step (Step 3 + Step 4):")
    print(
        "  uv run python -m src.experiments.ensemble3models.optuna_tune \\\n"
        f"    --experiment-number {win_exp} \\\n"
        f"    --run-id {win_run} \\\n"
        f"    --study-name optimize_head_{win_run} \\\n"
        "    --objective loss"
    )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(rows_out, indent=2))


if __name__ == "__main__":
    main()
