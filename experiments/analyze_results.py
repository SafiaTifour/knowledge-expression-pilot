"""Recompute metrics and figures from saved raw model outputs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis import load_records, run_analysis  # noqa: E402
from src.dataset import load_dataset  # noqa: E402
from src.evaluation import evaluate_response  # noqa: E402
from src.prompt_conditions import build_prompt  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze saved pilot raw outputs.")
    parser.add_argument("--run-name", required=True, help="Run name used by run_experiment.py.")
    parser.add_argument("--results-dir", default="results", help="Results directory.")
    parser.add_argument("--records", help="Optional explicit path to a raw JSONL file.")
    parser.add_argument("--config", default=str(ROOT / "config.yaml"), help="Config with dataset path/seed.")
    parser.add_argument("--dataset", help="Override dataset.path used for --rescore.")
    parser.add_argument(
        "--rescore",
        action="store_true",
        help="Recompute free-form evaluations from raw outputs with the current evaluator.",
    )
    parser.add_argument("--seed", type=int, default=20261217, help="Bootstrap seed.")
    parser.add_argument("--bootstrap", type=int, default=10000, help="Bootstrap resamples.")
    parser.add_argument("--confidence", type=float, default=0.95, help="Confidence level.")
    parser.add_argument("--no-figures", action="store_true", help="Skip figure generation.")
    return parser.parse_args()


def rescore_freeform(
    records: list[dict],
    config_path: str,
    seed: int,
    dataset_override: str | None = None,
) -> list[dict]:
    with Path(config_path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    dataset_path = Path(
        dataset_override
        or (config.get("dataset") or {}).get("path", "data/questions.json")
    )
    if not dataset_path.is_absolute():
        dataset_path = ROOT / dataset_path
    dataset = load_dataset(dataset_path)
    by_id = dataset.by_id()
    rescored: list[dict] = []
    for record in records:
        condition = record.get("condition")
        if condition == "D":
            rescored.append(record)
            continue
        question = by_id[record["question_id"]]
        spec = build_prompt(question, condition, seed)
        updated = dict(record)
        updated["evaluation"] = evaluate_response(
            question, spec, record.get("raw_output", "")
        )
        rescored.append(updated)
    return rescored


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    args = parse_args()
    results_dir = Path(args.results_dir)
    if not results_dir.is_absolute():
        results_dir = ROOT / results_dir
    records_path = (
        Path(args.records)
        if args.records
        else results_dir / "raw_outputs" / f"{args.run_name}.jsonl"
    )
    if not records_path.exists():
        print(f"Error: raw output file not found: {records_path}", file=sys.stderr)
        raise SystemExit(1)

    records = load_records(records_path)
    if args.rescore:
        records = rescore_freeform(records, args.config, 20261217, args.dataset)
        print(f"Rescored free-form evaluations for {len(records)} records with the current evaluator.")
    summary = run_analysis(
        records,
        results_dir,
        run_name=args.run_name,
        seed=args.seed,
        n_boot=args.bootstrap,
        confidence=args.confidence,
        make_figures=not args.no_figures,
    )
    print(f"Analyzed {len(records)} records from {records_path}")
    print("Accuracy by condition (needs_review counted as non-correct):")
    for condition, row in summary["overall"].items():
        accuracy_pct = row["accuracy_pct"] if row["accuracy_pct"] is not None else float("nan")
        ci_low = row["accuracy_ci_low_pct"] if row["accuracy_ci_low_pct"] is not None else float("nan")
        ci_high = row["accuracy_ci_high_pct"] if row["accuracy_ci_high_pct"] is not None else float("nan")
        print(
            f"  {condition} {row['condition_name']}: {row['correct']}/{row['n']} "
            f"({accuracy_pct:.1f}%, 95% Wilson CI {ci_low:.1f}-{ci_high:.1f}), "
            f"needs_review={row['needs_review']}"
        )
    recovery = summary["recovery"]["any_alternative"]
    if recovery["rate_pct"] is None:
        print(
            "Recovery among A-strict-incorrect: "
            f"{recovery['numerator']}/{recovery['denominator']} (undefined; no strict A failures)"
        )
    else:
        print(
            "Recovery among A-strict-incorrect: "
            f"{recovery['numerator']}/{recovery['denominator']} ({recovery['rate_pct']:.1f}%)"
        )
    print(f"Summary: {results_dir / 'metrics' / (args.run_name + '_summary.json')}")
    print(f"Per-item table: {results_dir / 'metrics' / (args.run_name + '_per_item.csv')}")


if __name__ == "__main__":
    main()
