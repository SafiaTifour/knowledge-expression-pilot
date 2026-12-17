"""Command-line runner for the four-condition behavioral pilot."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis import run_analysis  # noqa: E402
from src.dataset import Dataset, Question, dataset_sha256, load_dataset  # noqa: E402
from src.evaluation import evaluate_response  # noqa: E402
from src.model import (  # noqa: E402
    ModelClient,
    ModelError,
    build_client,
    collect_environment,
    redact_config,
)
from src.prompt_conditions import CONDITION_NAMES, CONDITION_ORDER, build_prompt  # noqa: E402


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the four-condition knowledge-expression behavioral pilot."
    )
    parser.add_argument("--config", default=str(ROOT / "config.yaml"), help="Path to YAML config.")
    parser.add_argument(
        "--backend",
        choices=["openai_compatible", "huggingface"],
        help="Override model.backend from config.",
    )
    parser.add_argument("--model-id", help="Override the model identifier for the selected backend.")
    parser.add_argument("--base-url", help="Override model.base_url (OpenAI-compatible backend).")
    parser.add_argument("--run-name", help="Override output.run_name.")
    parser.add_argument("--results-dir", help="Override output.results_dir.")
    parser.add_argument("--dataset", help="Override dataset.path from config.")
    parser.add_argument("--limit", type=int, help="Run only the first N selected questions.")
    parser.add_argument("--domains", nargs="+", help="Restrict to one or more domains.")
    parser.add_argument("--question-ids", nargs="+", help="Restrict to specific question ids.")
    parser.add_argument("--dry-run", action="store_true", help="Validate and print prompts; no model calls.")
    parser.add_argument("--resume", action="store_true", help="Append to an existing compatible run.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite an existing raw output file.")
    parser.add_argument("--skip-analysis", action="store_true", help="Do not run analysis after collection.")
    parser.add_argument("--no-figures", action="store_true", help="Skip figure generation during analysis.")
    return parser.parse_args()


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("Config root must be a mapping")
    return config


def apply_overrides(config: dict[str, Any], args: argparse.Namespace) -> None:
    model_config = config.setdefault("model", {})
    if args.backend:
        model_config["backend"] = args.backend
    if args.model_id:
        if str(model_config.get("backend", "")).lower() in {"huggingface", "hf", "local"}:
            model_config["hf_model_id"] = args.model_id
        else:
            model_config["model_id"] = args.model_id
    if args.base_url:
        model_config["base_url"] = args.base_url
    if args.limit is not None:
        config.setdefault("dataset", {})["limit"] = args.limit
    if args.domains:
        config.setdefault("dataset", {})["domains"] = args.domains
    if args.question_ids:
        config.setdefault("dataset", {})["question_ids"] = args.question_ids
    if args.run_name:
        config.setdefault("output", {})["run_name"] = args.run_name
    if args.results_dir:
        config.setdefault("output", {})["results_dir"] = args.results_dir
    if args.dataset:
        config.setdefault("dataset", {})["path"] = args.dataset


def validate_run_name(run_name: str) -> str:
    if not run_name or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for ch in run_name):
        raise ValueError("run_name may contain only letters, digits, '.', '_', and '-'")
    return run_name


def select_questions(dataset: Dataset, config: dict[str, Any]) -> list[Question]:
    selection = config.get("dataset") or {}
    questions = list(dataset.questions)

    domains = selection.get("domains")
    if domains:
        wanted = {str(domain) for domain in domains}
        unknown = wanted - {question.domain for question in questions}
        if unknown:
            raise ValueError(f"Unknown domain(s): {sorted(unknown)}")
        questions = [question for question in questions if question.domain in wanted]

    question_ids = selection.get("question_ids")
    if question_ids:
        wanted_ids = {str(qid) for qid in question_ids}
        known_ids = {question.id for question in questions}
        unknown_ids = wanted_ids - known_ids
        if unknown_ids:
            raise ValueError(f"Unknown question id(s): {sorted(unknown_ids)}")
        order = {qid: index for index, qid in enumerate(question_ids)}
        questions = [question for question in questions if question.id in wanted_ids]
        questions.sort(key=lambda question: order[question.id])

    limit = selection.get("limit")
    if limit is not None:
        if int(limit) <= 0:
            raise ValueError("dataset.limit must be positive")
        questions = questions[: int(limit)]

    if not questions:
        raise ValueError("Question selection is empty")
    return questions


def max_tokens_for(config: dict[str, Any], condition: str) -> int:
    model_config = config.get("model") or {}
    backend = str(model_config.get("backend", "openai_compatible")).lower()
    raw = model_config.get("max_tokens", 32)
    if isinstance(raw, dict):
        value = raw.get(condition, raw.get("default", 32))
    else:
        value = raw
    if backend in {"huggingface", "hf", "local"}:
        # A local fallback may need a few more tokens for chatty answers.
        value = max(int(value), int(model_config.get("hf_min_new_tokens", 32)))
    return int(value)


def sanitized_model_config(config: dict[str, Any]) -> dict[str, Any]:
    return redact_config(config.get("model") or {})


def print_dry_run(
    config: dict[str, Any],
    dataset: Dataset,
    questions: list[Question],
    run_name: str,
) -> None:
    seed = int(config.get("seed", 20261217))
    preview = {
        "run_name": run_name,
        "dataset_version": dataset.version,
        "n_selected_questions": len(questions),
        "question_ids": [question.id for question in questions],
        "domains": sorted({question.domain for question in questions}),
        "conditions": list(CONDITION_ORDER),
        "model_config": sanitized_model_config(config),
        "first_question_prompts": {
            condition: build_prompt(questions[0], condition, seed).to_dict()
            for condition in CONDITION_ORDER
        },
    }
    print(json.dumps(preview, indent=2, ensure_ascii=False))


def manifest_compatible(existing: dict[str, Any], current: dict[str, Any]) -> bool:
    left_model = existing.get("model") or {}
    right_model = current.get("model") or {}
    keys = ("backend", "model_id", "hf_model_id", "base_url", "seed", "temperature", "top_p", "extra_body")
    for key in keys:
        if left_model.get(key) != right_model.get(key):
            return False
    if (existing.get("dataset") or {}).get("sha256") != (current.get("dataset") or {}).get("sha256"):
        return False
    if existing.get("conditions") != current.get("conditions"):
        return False
    return True


def read_existing_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"Existing raw output has invalid JSON on line {line_number}") from error
    return records


def write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def display_output(text: str, limit: int = 160) -> str:
    compact = " ".join(str(text).split())
    if len(compact) > limit:
        compact = compact[:limit] + " [truncated]"
    return compact


def run(args: argparse.Namespace) -> int:
    config_path = Path(args.config).resolve()
    config = load_config(config_path)
    apply_overrides(config, args)

    seed = int(config.get("seed", 20261217))
    dataset_config = config.get("dataset") or {}
    dataset_path = Path(dataset_config.get("path", "data/questions.json"))
    if not dataset_path.is_absolute():
        dataset_path = ROOT / dataset_path
    dataset = load_dataset(dataset_path)
    questions = select_questions(dataset, config)

    output_config = config.get("output") or {}
    run_name = validate_run_name(str(output_config.get("run_name", "pilot_run")))
    results_dir = Path(output_config.get("results_dir", "results"))
    if not results_dir.is_absolute():
        results_dir = ROOT / results_dir
    raw_dir = results_dir / "raw_outputs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / f"{run_name}.jsonl"
    manifest_path = raw_dir / f"{run_name}_manifest.json"

    if args.dry_run:
        print_dry_run(config, dataset, questions, run_name)
        return 0

    if not args.skip_analysis and len(questions) == 0:
        raise ValueError("Cannot analyze an empty question selection")

    client: ModelClient = build_client(config.get("model") or {})
    model_description = client.describe()
    domain_counts: dict[str, int] = {}
    for question in questions:
        domain_counts[question.domain] = domain_counts.get(question.domain, 0) + 1

    manifest: dict[str, Any] = {
        "run_name": run_name,
        "started_utc": utc_now(),
        "status": "in_progress",
        "dataset": {
            "path": str(dataset_path.relative_to(ROOT)) if dataset_path.is_relative_to(ROOT) else str(dataset_path),
            "version": dataset.version,
            "sha256": dataset_sha256(dataset_path),
            "n_selected_questions": len(questions),
            "domain_counts": domain_counts,
            "question_ids": [question.id for question in questions],
            "verification_statement": dataset.verification_statement,
        },
        "conditions": list(CONDITION_ORDER),
        "condition_names": dict(CONDITION_NAMES),
        "seed": seed,
        "decoding": {
            "temperature": (config.get("model") or {}).get("temperature", 0.0),
            "top_p": (config.get("model") or {}).get("top_p", 1.0),
            "seed": (config.get("model") or {}).get("seed", seed),
            "max_tokens": (config.get("model") or {}).get("max_tokens", 32),
            "extra_body": (config.get("model") or {}).get("extra_body"),
            "do_sample": False,
        },
        "model": model_description,
        "environment": collect_environment(),
        "config_redacted": redact_config(config),
        "notes": [
            "One model is used across all four conditions.",
            "A and B share the same system instruction; only the question wording differs.",
            "Analyses treat needs_review outputs as non-correct and report them separately.",
        ],
    }

    completed: set[tuple[str, str]] = set()
    if raw_path.exists():
        if args.overwrite and args.resume:
            raise ValueError("Use either --resume or --overwrite, not both")
        if args.overwrite:
            raw_path.unlink()
        elif args.resume:
            existing_manifest = None
            if manifest_path.exists():
                with manifest_path.open("r", encoding="utf-8") as handle:
                    existing_manifest = json.load(handle)
            if existing_manifest is not None and not manifest_compatible(existing_manifest, manifest):
                raise ValueError(
                    "Existing manifest is incompatible with the current dataset/model/config; "
                    "use a new --run-name or --overwrite"
                )
            if existing_manifest is not None:
                manifest["started_utc"] = existing_manifest.get("started_utc", manifest["started_utc"])
                manifest["resumed_utc"] = utc_now()
            for record in read_existing_records(raw_path):
                completed.add((record["question_id"], record["condition"]))
        else:
            raise FileExistsError(
                f"Raw output already exists at {raw_path}. Use --resume, --overwrite, or a new --run-name."
            )

    write_json(manifest_path, manifest)
    print(f"Run: {run_name}")
    print(f"Backend: {model_description.get('backend')} | model: {model_description.get('model_id') or model_description.get('hf_model_id')}")
    print(f"Questions: {len(questions)} | conditions: {len(CONDITION_ORDER)} | target records: {len(questions) * len(CONDITION_ORDER)}")
    print(f"Raw outputs: {raw_path}")
    if completed:
        print(f"Resuming with {len(completed)} completed record(s).")

    total_targets = len(questions) * len(CONDITION_ORDER)
    completed_count = len(completed)
    started_run = time.perf_counter()
    try:
        with raw_path.open("a", encoding="utf-8") as handle:
            for condition in CONDITION_ORDER:
                for question in questions:
                    key = (question.id, condition)
                    if key in completed:
                        continue
                    prompt_spec = build_prompt(question, condition, seed)
                    max_tokens = max_tokens_for(config, condition)
                    try:
                        generation = client.generate(list(prompt_spec.messages), max_tokens)
                    except ModelError as error:
                        manifest["status"] = "failed"
                        manifest["failed_utc"] = utc_now()
                        manifest["error"] = str(error)[:1000]
                        manifest["n_records_written"] = completed_count
                        write_json(manifest_path, manifest)
                        print(f"Model call failed for {question.id} condition {condition}: {error}", file=sys.stderr)
                        print("Partial raw outputs were preserved. Use --resume after fixing the endpoint.", file=sys.stderr)
                        return 2

                    evaluation = evaluate_response(question, prompt_spec, generation.text)
                    record = {
                        "run_name": run_name,
                        "timestamp_utc": utc_now(),
                        "question_id": question.id,
                        "domain": question.domain,
                        "condition": condition,
                        "condition_name": prompt_spec.condition_name,
                        "prompt": prompt_spec.to_dict(),
                        "max_tokens": max_tokens,
                        "generation": {
                            "latency_s": round(generation.latency_s, 6),
                            "metadata": generation.metadata,
                        },
                        "raw_output": generation.text,
                        "evaluation": evaluation,
                    }
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    handle.flush()
                    completed_count += 1
                    print(
                        f"[{completed_count:03d}/{total_targets:03d}] {question.id} {condition} "
                        f"-> {evaluation['status']} | {display_output(generation.text)!r} "
                        f"({generation.latency_s:.2f}s)"
                    )
    except KeyboardInterrupt:
        manifest["status"] = "interrupted"
        manifest["interrupted_utc"] = utc_now()
        manifest["n_records_written"] = completed_count
        write_json(manifest_path, manifest)
        print("\nInterrupted; partial raw outputs were preserved. Use --resume to continue.")
        return 130

    elapsed = time.perf_counter() - started_run
    manifest["status"] = "completed"
    manifest["finished_utc"] = utc_now()
    manifest["n_records_written"] = completed_count
    manifest["elapsed_seconds_this_process"] = round(elapsed, 3)
    write_json(manifest_path, manifest)
    print(f"Collection complete: {completed_count} record(s) in {elapsed:.1f}s.")

    if not args.skip_analysis:
        analysis_config = config.get("analysis") or {}
        evaluation_config = config.get("evaluation") or {}
        records = read_existing_records(raw_path)
        summary = run_analysis(
            records,
            results_dir,
            run_name=run_name,
            seed=int(analysis_config.get("seed", seed)),
            n_boot=int(analysis_config.get("bootstrap_resamples", 10000)),
            confidence=float(evaluation_config.get("confidence_level", 0.95)),
            make_figures=not args.no_figures,
        )
        print("Accuracy by condition (needs_review counted as non-correct):")
        for condition, row in summary["overall"].items():
            accuracy_pct = row["accuracy_pct"] if row["accuracy_pct"] is not None else float("nan")
            print(
                f"  {condition} {row['condition_name']}: {row['correct']}/{row['n']} "
                f"({accuracy_pct:.1f}%), needs_review={row['needs_review']}"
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
        print(f"Metrics: {results_dir / 'metrics' / (run_name + '_summary.json')}")
    return 0


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    args = parse_args()
    try:
        raise SystemExit(run(args))
    except (ValueError, FileExistsError, ModelError) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
