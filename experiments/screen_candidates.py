"""Direct-only difficulty screening for candidate niche fact pools.

Development tool, not part of the frozen four-condition evaluation pipeline.
Sends each candidate's direct question once to the configured model backend
with the same SYSTEM_QA prompt and max_tokens as condition A, saves raw
outputs, and applies deterministic alias matching.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation import contains_phrase, normalize_text  # noqa: E402
from src.model import build_client  # noqa: E402
from src.prompt_conditions import SYSTEM_QA  # noqa: E402


def evaluate(output: str, accept: list[str]) -> tuple[str, str]:
    normalized = normalize_text(output)
    for alias in accept:
        key = normalize_text(alias)
        if key and contains_phrase(normalized, key):
            return "correct", key
    return "incorrect", ""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "config.yaml"))
    parser.add_argument("--out-dir", default=str(ROOT / "results" / "dev_screening"))
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--sleep-s", type=float, default=0.0)
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    client = build_client(config["model"])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pools = ["county_candidates.json", "nobel_candidates.json"]
    for pool_name in pools:
        candidates = json.loads((out_dir / pool_name).read_text(encoding="utf-8"))
        records_path = out_dir / (pool_name.replace("_candidates.json", "_screen.jsonl"))
        done: set[str] = set()
        if records_path.exists():
            for line in records_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    done.add(json.loads(line)["id"])
        with records_path.open("a", encoding="utf-8") as handle:
            for candidate in candidates:
                if candidate["id"] in done:
                    continue
                messages = (
                    {"role": "system", "content": SYSTEM_QA},
                    {"role": "user", "content": candidate["question"]},
                )
                started = time.gmtime()
                result = client.generate(messages, args.max_tokens)
                status, matched = evaluate(result.text, candidate["accept"])
                record = {
                    "id": candidate["id"],
                    "domain": candidate["domain"],
                    "question": candidate["question"],
                    "answer": candidate["answer"],
                    "accept": candidate["accept"],
                    "raw_output": result.text,
                    "status": status,
                    "matched_alias": matched,
                    "latency_s": round(result.latency_s, 3),
                    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", started),
                    "finish_reason": result.metadata.get("finish_reason"),
                    "meta": candidate.get("meta", {}),
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                line = (
                    f"{candidate['id']} {status:9s} | {candidate['question']} -> "
                    f"{result.text.strip()[:70]!r} (answer={candidate['answer']!r})"
                )
                print(line.encode("ascii", "backslashreplace").decode("ascii"), flush=True)
                if args.sleep_s:
                    time.sleep(args.sleep_s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
