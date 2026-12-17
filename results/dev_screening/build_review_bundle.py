"""Generate the plain-text review bundle under review_bundle/.

Reads existing artifacts (datasets, raw outputs, metrics, audits, logs,
manifests, code) and writes numbered UTF-8 .txt files for independent inspection.
No model calls and no network access. Files 00, 01, and 13 are authored
separately; this script writes 02-12 and the final hash list 14.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "review_bundle"
RESULTS = ROOT / "results"
DEV = RESULTS / "dev_screening"
METRICS = RESULTS / "metrics"
RAW = RESULTS / "raw_outputs"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def j(value: object) -> str:
    return json.dumps(value, ensure_ascii=False)


def write(name: str, text: str) -> None:
    if not text.endswith("\n"):
        text += "\n"
    path = OUT / name
    path.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {name}: {len(text.encode('utf-8'))} bytes")


def banner(title: str, char: str = "=") -> str:
    line = char * 100
    return f"\n{line}\n{title}\n{line}\n"


def sub_banner(title: str) -> str:
    line = "-" * 100
    return f"\n{line}\n{title}\n{line}\n"


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


# --------------------------------------------------------------------------
# 02: datasets
# --------------------------------------------------------------------------

DATASET_SPECS = [
    ("data/questions.json", "Original general-knowledge set (run pilot_qwen3_32b)"),
    ("data/challenge_questions.json", "Challenge general-knowledge set (run challenge_qwen3_32b)"),
    ("data/hard_questions.json", "Hard general-knowledge set (run hard_qwen3_32b)"),
    ("data/nobel_questions.json", "Nobel laureates niche set (run nobel_qwen3_32b, dataset v1.0.1)"),
]

ITEM_FIELD_ORDER = [
    "id",
    "domain",
    "direct_question",
    "paraphrase_question",
    "cloze_statement",
    "answer",
    "aliases",
    "distractors",
    "source",
]


def build_datasets() -> None:
    chunks = [
        banner("02: ALL DATASET FILES, METADATA, AND ITEMS (FULL)"),
        "Each dataset JSON is reproduced field by field for every item. Dataset files are UTF-8 JSON.\n",
    ]
    for relpath, label in DATASET_SPECS:
        path = ROOT / relpath
        data = load_json(path)
        questions = data["questions"]
        chunks.append(banner(f"{relpath} | {label}"))
        chunks.append(f"sha256: {sha256_file(path)}")
        chunks.append(f"bytes: {path.stat().st_size}")
        for key, value in data.items():
            if key == "questions":
                continue
            if isinstance(value, str):
                chunks.append(f"{key}: {value}")
            else:
                chunks.append(f"{key}: {j(value)}")
        domain_counts = Counter(q.get("domain", "(none)") for q in questions)
        chunks.append(f"n_questions: {len(questions)}")
        chunks.append(f"domain_counts: {dict(sorted(domain_counts.items()))}")
        for index, q in enumerate(questions, start=1):
            chunks.append(sub_banner(f"{relpath} item {index}/{len(questions)}: {q['id']}"))
            for field in ITEM_FIELD_ORDER:
                if field not in q:
                    continue
                value = q[field]
                if field == "id":
                    continue
                if isinstance(value, list):
                    chunks.append(f"{field} ({len(value)}): {j(value)}")
                elif isinstance(value, str):
                    chunks.append(f"{field}: {value}")
                else:
                    chunks.append(f"{field}: {j(value)}")
            extra = [k for k in q if k not in ITEM_FIELD_ORDER]
            for field in extra:
                chunks.append(f"{field}: {j(q[field])}")
    write("02_DATASETS_ALL_ITEMS.txt", "\n".join(chunks))


# --------------------------------------------------------------------------
# 03: screening
# --------------------------------------------------------------------------

NOBEL_SCREEN_MANUAL_CORRECT = {
    "nob_004": "counted correct after inspection: 'Karl Manne Georg Siegbahn' names Manne Siegbahn",
    "nob_014": "counted correct after inspection: 'Peter D. Mitchell' names Peter Mitchell",
    "nob_019": "counted correct after inspection: 'Corneille Jean Francois Heymans' names Corneille Heymans",
    "nob_027": "counted correct after inspection: 'Pearl S. Buck' names Pearl Buck",
    "nob_047": "counted correct after inspection: 'Richard Thaler' names Richard H. Thaler",
}


def build_screening() -> None:
    chunks = [
        banner("03: DIRECT-ONLY SCREENING OF NICHE CANDIDATE POOLS (FULL)"),
        """Method: each candidate question was sent once to the hosted model with condition-A
system prompt ("Answer the question with a short, direct answer. Do not explain."),
no answer options, max_tokens=32, temperature=0.0, top_p=1.0, seed=20261217,
chat_template_kwargs.enable_thinking=false. The screening script is
experiments/screen_candidates.py. Status in the JSONL files was assigned by the
same deterministic alias-containment evaluator, with accept lists limited to the
forms in the candidate file. For the Nobel pool, five outputs that named the
correct laureate in a different name form were counted correct after manual
inspection; they are marked explicitly below and the correction is derived from
results/dev_screening/nobel_audit.txt. County-seat outputs were inspected and no
correction was needed (strict correct ids: cs_001, cs_021).
Screening artifacts: results/dev_screening/county_candidates.json,
county_screen.jsonl, nobel_candidates.json, nobel_screen.jsonl.
""",
    ]

    county_candidates = {c["id"]: c for c in load_json(DEV / "county_candidates.json")}
    county_rows = load_jsonl(DEV / "county_screen.jsonl")
    chunks.append(banner(f"US COUNTY SEATS: POOL {len(county_rows)} CANDIDATES (rejected domain)"))
    county_strict = Counter(r["status"] for r in county_rows)
    chunks.append(f"strict status counts: {dict(sorted(county_strict.items()))}")
    chunks.append(f"correct ids (strict): {[r['id'] for r in county_rows if r['status'] == 'correct']}")
    for index, r in enumerate(county_rows, start=1):
        cand = county_candidates.get(r["id"], {})
        chunks.append(sub_banner(f"county {index}/{len(county_rows)}: {r['id']}"))
        chunks.append(f"question: {r['question']}")
        chunks.append(f"expected answer: {r['answer']}")
        chunks.append(f"accept list: {j(r['accept'])}")
        chunks.append(f"source: {cand.get('source', '(not present)')}")
        chunks.append(f"meta: {j(r['meta'])}")
        chunks.append(f"raw_output: {j(r['raw_output'])}")
        chunks.append(
            f"strict_status: {r['status']} | matched_alias: {j(r['matched_alias'])} | "
            f"finish_reason: {r['finish_reason']} | latency_s: {r['latency_s']} | timestamp_utc: {r['timestamp_utc']}"
        )

    nobel_candidates = {c["id"]: c for c in load_json(DEV / "nobel_candidates.json")}
    nobel_rows = load_jsonl(DEV / "nobel_screen.jsonl")
    chunks.append(banner(f"NOBEL LAUREATES: POOL {len(nobel_rows)} CANDIDATES (accepted domain)"))
    strict_status = Counter(r["status"] for r in nobel_rows)
    strict_correct_ids = [r["id"] for r in nobel_rows if r["status"] == "correct"]
    corrected_correct = set(strict_correct_ids) | set(NOBEL_SCREEN_MANUAL_CORRECT)
    chunks.append(f"strict status counts: {dict(sorted(strict_status.items()))}")
    chunks.append(f"strict correct ({len(strict_correct_ids)}): {j(strict_correct_ids)}")
    chunks.append(f"manual corrections applied ({len(NOBEL_SCREEN_MANUAL_CORRECT)}): {j(sorted(NOBEL_SCREEN_MANUAL_CORRECT))}")
    chunks.append(
        f"final counted correct: {len(corrected_correct)}/48 ({len(corrected_correct)/48*100:.1f}%); "
        f"failed: {48-len(corrected_correct)}/48 ({(48-len(corrected_correct))/48*100:.1f}%)"
    )
    by_cat = defaultdict(lambda: [0, 0])
    for r in nobel_rows:
        cat = r["meta"]["category"]
        by_cat[cat][1] += 1
        if r["id"] not in corrected_correct:
            by_cat[cat][0] += 1
    chunks.append("failures by category (failed / screened): " + j(dict(sorted(by_cat.items()))))
    for index, r in enumerate(nobel_rows, start=1):
        cand = nobel_candidates.get(r["id"], {})
        final_correct = r["id"] in corrected_correct
        chunks.append(sub_banner(f"nobel screening {index}/{len(nobel_rows)}: {r['id']}"))
        chunks.append(f"question: {r['question']}")
        chunks.append(f"expected answer (API name form): {r['answer']}")
        chunks.append(f"accept list: {j(r['accept'])}")
        chunks.append(f"source: {cand.get('source', '(not present)')}")
        chunks.append(f"meta: {j(r['meta'])}")
        chunks.append(f"raw_output: {j(r['raw_output'])}")
        chunks.append(
            f"strict_status: {r['status']} | matched_alias: {j(r['matched_alias'])} | "
            f"finish_reason: {r['finish_reason']} | latency_s: {r['latency_s']} | timestamp_utc: {r['timestamp_utc']}"
        )
        if r["id"] in NOBEL_SCREEN_MANUAL_CORRECT:
            chunks.append(f"manual_review: {NOBEL_SCREEN_MANUAL_CORRECT[r['id']]}")
        chunks.append(f"counted_correct_for_screening_decision: {final_correct}")

    chunks.append(banner("SCREENING-TO-EVALUATION EXCLUSION CHECK"))
    nobel_questions = load_json(ROOT / "data/nobel_questions.json")["questions"]
    import re
    import unicodedata

    def simple_norm(text: str) -> str:
        text = unicodedata.normalize("NFKD", text)
        text = "".join(ch for ch in text if not unicodedata.combining(ch))
        text = text.lower().replace(".", " ").replace("-", " ")
        return " ".join(text.split())

    screened_pairs = {(r["meta"]["year"], r["meta"]["category"]) for r in nobel_rows}
    eval_pairs = set()
    for q in nobel_questions:
        match = re.search(r", (\d{4}) ([^)]+)\)", q["source"])
        assert match, q["id"]
        eval_pairs.add((int(match.group(1)), match.group(2)))
    screened_names = {simple_norm(r["answer"]) for r in nobel_rows}
    eval_names = {simple_norm(q["answer"]) for q in nobel_questions}
    eval_alias_names = {simple_norm(a) for q in nobel_questions for a in q["aliases"]}
    chunks.append(f"screened year-category pairs: {len(screened_pairs)}; evaluation year-category pairs: {len(eval_pairs)}")
    chunks.append(f"overlap of year-category pairs: {len(screened_pairs & eval_pairs)} {j(sorted(screened_pairs & eval_pairs))}")
    chunks.append(f"overlap of canonical laureate names: {len(screened_names & eval_names)} {j(sorted(screened_names & eval_names))}")
    chunks.append(f"overlap of screened names with evaluation aliases: {len(screened_names & eval_alias_names)} {j(sorted(screened_names & eval_alias_names))}")
    chunks.append("Recomputed in this bundle from results/dev_screening/nobel_screen.jsonl and data/nobel_questions.json.")
    write("03_SCREENING_FULL.txt", "\n".join(chunks))


# --------------------------------------------------------------------------
# 04: summaries
# --------------------------------------------------------------------------

SUMMARY_SPECS = [
    ("results/metrics/pilot_qwen3_32b_summary.json", "FINAL hosted run: original 60-item set", False),
    ("results/metrics/challenge_qwen3_32b_summary.json", "FINAL hosted run: challenge 60-item set", False),
    ("results/metrics/hard_qwen3_32b_summary.json", "FINAL hosted run: hard 80-item set", False),
    ("results/metrics/pooled_200_qwen3_32b_summary.json", "FINAL hosted exploratory pooled analysis (200 items, derived from the three raw files)", False),
    ("results/metrics/nobel_qwen3_32b_summary.json", "FINAL hosted run: Nobel niche pilot, 96 items, dataset v1.0.1", False),
    ("results/dev_screening/nobel_v1_0_0_archive/nobel_qwen3_32b_summary.json", "SUPERSEDED: Nobel v1.0.0 run (pre-alias-fix), archived before rerun on v1.0.1", True),
    ("results/fallback_local_qwen2_5_0_5b/metrics/fallback_local_qwen2_5_0_5b_summary.json", "HISTORICAL pipeline validation: local CPU Qwen2.5-0.5B-Instruct on an early dataset version, earlier evaluator revision; not a result used in the report", True),
    ("results/smoke_test/metrics/smoke_local_2q_summary.json", "HISTORICAL smoke test: 2 items, 8 records, local CPU model, earliest pipeline state", True),
]


def build_summaries() -> None:
    chunks = [banner("04: ALL ANALYSIS SUMMARY JSON FILES (PRETTY-PRINTED IN FULL)")]
    for relpath, label, historical in SUMMARY_SPECS:
        path = ROOT / relpath
        data = load_json(path)
        tag = " [SUPERSEDED/HISTORICAL - NOT THE FINAL RESULT]" if historical else " [FINAL]"
        chunks.append(banner(f"{relpath} | {label}{tag}"))
        chunks.append(f"sha256: {sha256_file(path)}")
        chunks.append(json.dumps(data, ensure_ascii=False, indent=2))
    write("04_RESULTS_SUMMARIES_ALL.txt", "\n".join(chunks))


# --------------------------------------------------------------------------
# 05: per-item tables
# --------------------------------------------------------------------------

CSV_SPECS = [
    ("results/metrics/pilot_qwen3_32b_per_item.csv", "FINAL: original 60-item set"),
    ("results/metrics/challenge_qwen3_32b_per_item.csv", "FINAL: challenge 60-item set"),
    ("results/metrics/hard_qwen3_32b_per_item.csv", "FINAL: hard 80-item set"),
    ("results/metrics/pooled_200_qwen3_32b_per_item.csv", "FINAL: pooled exploratory 200 items"),
    ("results/metrics/nobel_qwen3_32b_per_item.csv", "FINAL: Nobel 96 items, dataset v1.0.1"),
    ("results/dev_screening/nobel_v1_0_0_archive/nobel_qwen3_32b_per_item.csv", "SUPERSEDED: Nobel v1.0.0 archive"),
    ("results/fallback_local_qwen2_5_0_5b/metrics/fallback_local_qwen2_5_0_5b_per_item.csv", "HISTORICAL: local fallback"),
    ("results/smoke_test/metrics/smoke_local_2q_per_item.csv", "HISTORICAL: smoke test"),
]


def build_per_item() -> None:
    chunks = [banner("05: ALL PER-ITEM CSV TABLES (VERBATIM)")]
    for relpath, label in CSV_SPECS:
        path = ROOT / relpath
        chunks.append(banner(f"{relpath} | {label}"))
        chunks.append(f"sha256: {sha256_file(path)}")
        chunks.append(path.read_text(encoding="utf-8").rstrip("\n"))
    write("05_PER_ITEM_TABLES_ALL.txt", "\n".join(chunks))


# --------------------------------------------------------------------------
# 06 / 06B / 07 / 07B: readable raw records
# --------------------------------------------------------------------------

EVAL_ORDER = [
    "status",
    "strict_correct",
    "reason",
    "evaluation_method",
    "parsed_answer",
    "normalized_output",
    "normalized_candidate",
    "accepted_answers_normalized",
    "matched_aliases",
    "matched_distractors",
    "selected_letter",
    "selected_option",
    "selected_index",
    "parse_method",
    "candidates",
    "option_order",
    "correct_option_index",
    "correct_option_letter",
]

EVAL_HEADER_KEYS = {"question_id", "domain", "condition", "condition_name", "raw_output"}


def render_record(rec: dict, index: int, total: int) -> str:
    prompt = rec["prompt"]
    gen = rec["generation"]
    meta = gen["metadata"]
    ev = rec["evaluation"]
    lines = ["=" * 100]
    lines.append(
        f"[{index}/{total}] {rec['question_id']} | condition {rec['condition']} ({rec['condition_name']}) | "
        f"domain={rec['domain']} | timestamp_utc={rec['timestamp_utc']}"
    )
    lines.append(f"run_name={rec['run_name']} | max_tokens={rec['max_tokens']}")
    for message in prompt["messages"]:
        lines.append(f"[{message['role']}]")
        lines.append(message["content"])
    lines.append(
        f"[prompt_meta] shuffle_seed={j(prompt.get('shuffle_seed'))} | option_order={j(prompt.get('option_order'))} | "
        f"correct_option_index={j(prompt.get('correct_option_index'))} | correct_option_letter={j(prompt.get('correct_option_letter'))}"
    )
    lines.append("[raw_output] (JSON string, exact)")
    lines.append(j(rec["raw_output"]))
    lines.append("[evaluation]")
    for key in EVAL_ORDER:
        if key in ev:
            lines.append(f"  {key}: {j(ev[key])}")
    for key in ev:
        if key not in EVAL_ORDER and key not in EVAL_HEADER_KEYS:
            lines.append(f"  {key}: {j(ev[key])}")
    lines.append("[generation]")
    lines.append(f"  latency_s: {j(gen['latency_s'])}")
    for key, value in meta.items():
        if key == "api_response":
            lines.append(f"  api_response: {j(value)}")
        else:
            lines.append(f"  {key}: {j(value)}")
    return "\n".join(lines)


def render_raw_file(relpath: str, title: str, label: str) -> str:
    path = ROOT / relpath
    records = load_jsonl(path)
    chunks = [banner(f"{relpath} | {label}")]
    chunks.append(title)
    chunks.append(f"sha256: {sha256_file(path)} | bytes: {path.stat().st_size} | records: {len(records)}")
    chunks.append(
        "Keys per record: run_name, timestamp_utc, question_id, domain, condition, condition_name, prompt, "
        "max_tokens, generation (latency_s, metadata), raw_output, evaluation. All field values are printed below; "
        "[raw_output] is the exact JSON-encoded output string."
    )
    for index, rec in enumerate(records, start=1):
        chunks.append(render_record(rec, index, len(records)))
    return "\n".join(chunks)


def build_raw_general() -> None:
    parts = [
        banner("06: RAW RECORDS FOR THE THREE GENERAL-KNOWLEDGE HOSTED RUNS (800 RECORDS, FINAL)"),
        "Readable rendering of results/raw_outputs/pilot_qwen3_32b.jsonl (240), challenge_qwen3_32b.jsonl (240), hard_qwen3_32b.jsonl (320).",
    ]
    parts.append(render_raw_file("results/raw_outputs/pilot_qwen3_32b.jsonl", "Rendering of every record in file order.", "FINAL hosted run, original 60-item set, dataset v1.2.0"))
    parts.append(render_raw_file("results/raw_outputs/challenge_qwen3_32b.jsonl", "Rendering of every record in file order.", "FINAL hosted run, challenge 60-item set, dataset v1.1.0"))
    parts.append(render_raw_file("results/raw_outputs/hard_qwen3_32b.jsonl", "Rendering of every record in file order.", "FINAL hosted run, hard 80-item set, dataset v1.2.0"))
    write("06_RAW_OUTPUTS_GENERAL_SETS.txt", "\n".join(parts))

    parts = [
        banner("06B: RAW RECORDS FOR HISTORICAL LOCAL-MODEL RUNS (248 RECORDS; NOT FINAL RESULTS)"),
        "These runs are pipeline history only: local Qwen/Qwen2.5-0.5B-Instruct on CPU with an earlier evaluator/dataset revision.",
    ]
    parts.append(render_raw_file("results/fallback_local_qwen2_5_0_5b/raw_outputs/fallback_local_qwen2_5_0_5b.jsonl", "Rendering of every record in file order.", "HISTORICAL local fallback, 60 items, dataset v1.0.0, earlier evaluator revision"))
    parts.append(render_raw_file("results/smoke_test/raw_outputs/smoke_local_2q.jsonl", "Rendering of every record in file order.", "HISTORICAL smoke test, 2 items"))
    write("06B_RAW_OUTPUTS_FALLBACK_SMOKE_HISTORICAL.txt", "\n".join(parts))

    parts = [
        banner("07: RAW RECORDS FOR THE FINAL NOBEL NICHE PILOT (384 RECORDS, DATASET v1.0.1)"),
        "Readable rendering of results/raw_outputs/nobel_qwen3_32b.jsonl. This is the authoritative final run used in REPORT.md.",
    ]
    parts.append(render_raw_file("results/raw_outputs/nobel_qwen3_32b.jsonl", "Rendering of every record in file order.", "FINAL hosted run, Nobel 96-item set, dataset v1.0.1"))
    write("07_RAW_OUTPUTS_NOBEL_FINAL.txt", "\n".join(parts))

    parts = [
        banner("07B: RAW RECORDS FOR THE SUPERSEDED NOBEL v1.0.0 RUN (384 RECORDS; ARCHIVE ONLY)"),
        "SUPERSEDED. This is the first Nobel run, scored against dataset v1.0.0 before aliases were added.",
        "Do not use these outputs or statuses as final results; use 07_RAW_OUTPUTS_NOBEL_FINAL.txt.",
        "Differences to v1.0.1: nl_012 A/B/C and nl_077 C statuses changed incorrect -> correct after alias fixes;",
        "8 D outputs differ only in verbosity with unchanged chosen option and unchanged status (see 08 for the record-level diff).",
    ]
    parts.append(render_raw_file("results/dev_screening/nobel_v1_0_0_archive/nobel_qwen3_32b.jsonl", "Rendering of every archived record in file order.", "SUPERSEDED archive: Nobel v1.0.0 run, dataset v1.0.0"))
    write("07B_RAW_OUTPUTS_NOBEL_V1_0_0_ARCHIVE.txt", "\n".join(parts))


# --------------------------------------------------------------------------
# 08: audits
# --------------------------------------------------------------------------

AUDIT_TEXT_SPECS = [
    (
        "results/dev_screening/nobel_dataset_validity_audit.txt",
        "FINAL v1.0.1: offline validity audit of the 96 items against the cached official API record (sole-laureate check 96/96, answers, aliases, distractors, templates, screening exclusion, condition D recomputation; 0 failed checks). Programmatic check, not a human review",
    ),
    (
        "results/dev_screening/nobel_audit.txt",
        "SCREENING AUDIT (48 Nobel candidates): every screening item, answer, and raw output; basis for the five manual name-form corrections",
    ),
    (
        "results/dev_screening/nobel_dataset_audit.txt",
        "SUPERSEDED DRAFT VIEW of dataset v1.0.0 (before the v1.0.1 alias additions; nl_012 aliases empty, nl_077 lacks middle-initial alias). Final items are in 02_DATASETS_ALL_ITEMS.txt",
    ),
    (
        "results/dev_screening/nobel_failure_review.txt",
        "FINAL v1.0.1: all 42 direct-QA (condition A) failures with alias/distractor audit and per-output analysis",
    ),
    (
        "results/dev_screening/nobel_examples_review.txt",
        "FINAL v1.0.1: 12 representative items with all four condition outputs, statuses, finish reasons, and D chosen option",
    ),
    (
        "results/dev_screening/nobel_final_audit.txt",
        "FINAL v1.0.1: D-wrong detail (17 items) and A-failure outcome matrix (42 items)",
    ),
    (
        "results/dev_screening/nobel_summary_dump.txt",
        "FINAL v1.0.1: console dump of summary numbers, patterns, recovery, per-category, paired tests",
    ),
    (
        "results/dev_screening/nobel_Acorrect_otherwrong_audit.txt",
        "SUPERSEDED v1.0.0 (pre-fix, 18 items): items correct under A with another condition wrong; superseded by final audit sections in this file",
    ),
    (
        "results/dev_screening/nobel_noncorrect_audit.txt",
        "SUPERSEDED v1.0.0 (pre-fix, 43 items): all non-correct outputs by item including nl_012 and nl_077, which became correct on v1.0.1",
    ),
]


def four_condition_block(by_item: dict, qid: str, question: dict, show_status: bool = True) -> str:
    lines = [f"{qid} | {question['direct_question']} | expected={j(question['answer'])}"]
    for cond in "ABCD":
        rec = by_item[qid][cond]
        ev = rec["evaluation"]
        line = f"  {cond}: {ev['status']} | raw_output={j(rec['raw_output'])} | reason={ev.get('reason')}"
        if cond == "D":
            line += (
                f" | correct_option_letter={ev.get('correct_option_letter')} | selected_letter={ev.get('selected_letter')}"
                f" | selected_option={j(ev.get('selected_option'))} | parse_method={ev.get('parse_method')}"
            )
        lines.append(line)
    return "\n".join(lines)


def build_audits() -> None:
    nobel_q = {q["id"]: q for q in load_json(ROOT / "data/nobel_questions.json")["questions"]}
    nobel_raw = load_jsonl(RAW / "nobel_qwen3_32b.jsonl")
    by_item = defaultdict(dict)
    for rec in nobel_raw:
        by_item[rec["question_id"]][rec["condition"]] = rec
    old_raw = load_jsonl(DEV / "nobel_v1_0_0_archive/nobel_qwen3_32b.jsonl")
    old_by_key = {(r["question_id"], r["condition"]): r for r in old_raw}

    chunks = [
        banner("08: ALL OUTPUT AUDITS (FINAL v1.0.1 DERIVED TABLES, RECORD DIFFS, AND EXISTING AUDIT FILES)"),
        """This file has two parts. Part 1 is recomputed directly from the final raw records and
datasets by build_review_bundle.py. Part 2 reproduces the existing audit text files in
results/dev_screening/ verbatim, each with an explicit final/superseded label.
""",
    ]

    # --- Part 1 ---
    chunks.append(banner("PART 1: TABLES RECOMPUTED FROM FINAL RAW RECORDS (v1.0.1) AND DATASETS"))

    chunks.append(sub_banner("8.1 Status counts by condition (final Nobel v1.0.1, 96 items per condition)"))
    for cond in "ABCD":
        statuses = Counter(by_item[q][cond]["evaluation"]["status"] for q in nobel_q)
        chunks.append(f"{cond} ({by_item[next(iter(nobel_q))][cond]['condition_name']}): {dict(sorted(statuses.items()))}")
    finish = Counter((r["condition"], r["generation"]["metadata"].get("finish_reason")) for r in nobel_raw)
    chunks.append(f"finish_reason counts by condition: {dict(sorted(finish.items()))}")

    afail = [qid for qid in nobel_q if by_item[qid]["A"]["evaluation"]["status"] == "incorrect"]
    chunks.append(sub_banner(f"8.2 All strict-incorrect outputs under condition A ({len(afail)} of 96)"))
    for qid in afail:
        q = nobel_q[qid]
        rec = by_item[qid]["A"]
        ev = rec["evaluation"]
        chunks.append(f"{qid} | {q['direct_question']} | expected={j(q['answer'])} | aliases={j(q['aliases'])}")
        chunks.append(f"  raw_output={j(rec['raw_output'])}")
        chunks.append(
            f"  status={ev['status']} | reason={ev['reason']} | matched_aliases={j(ev['matched_aliases'])} | "
            f"matched_distractors={j(ev['matched_distractors'])} | finish_reason={rec['generation']['metadata'].get('finish_reason')}"
        )

    dfail = [qid for qid in nobel_q if by_item[qid]["D"]["evaluation"]["status"] == "incorrect"]
    chunks.append(sub_banner(f"8.3 All strict-incorrect outputs under condition D ({len(dfail)} of 96)"))
    for qid in dfail:
        q = nobel_q[qid]
        rec = by_item[qid]["D"]
        ev = rec["evaluation"]
        selected_is_distractor = ev.get("selected_option") in q["distractors"] if ev.get("selected_option") is not None else None
        chunks.append(f"{qid} | {q['direct_question']} | expected={j(q['answer'])}")
        chunks.append(f"  option_order={j(ev.get('option_order'))}")
        chunks.append(
            f"  correct_option_letter={ev.get('correct_option_letter')} (index {ev.get('correct_option_index')}) | "
            f"selected_letter={ev.get('selected_letter')} | selected_option={j(ev.get('selected_option'))} | "
            f"selected_index={ev.get('selected_index')} | parse_method={ev.get('parse_method')}"
        )
        chunks.append(
            f"  raw_output={j(rec['raw_output'])} | status={ev['status']} | reason={ev['reason']} | "
            f"selected_option_is_listed_distractor={selected_is_distractor} | selected_equals_correct={ev.get('selected_index') == ev.get('correct_option_index')}"
        )

    ad = [qid for qid in nobel_q if by_item[qid]["A"]["evaluation"]["status"] == "correct" and by_item[qid]["D"]["evaluation"]["status"] == "incorrect"]
    chunks.append(sub_banner(f"8.4 Items correct under A and incorrect under D ({len(ad)})"))
    for qid in ad:
        chunks.append(four_condition_block(by_item, qid, nobel_q[qid]))

    allinc = [qid for qid in nobel_q if all(by_item[qid][c]["evaluation"]["status"] == "incorrect" for c in "ABCD")]
    chunks.append(sub_banner(f"8.5 Items incorrect under all four conditions ({len(allinc)})"))
    for qid in allinc:
        chunks.append(four_condition_block(by_item, qid, nobel_q[qid]))

    lenient = [("nl_012", "C"), ("nl_035", "A"), ("nl_035", "B"), ("nl_035", "C"), ("nl_051", "B"), ("nl_079", "B")]
    chunks.append(sub_banner("8.6 Correct-scored free-form outputs that name a second, unlisted laureate ('lenient' rule outputs)"))
    for qid, cond in lenient:
        rec = by_item[qid][cond]
        ev = rec["evaluation"]
        assert ev["status"] == "correct", (qid, cond)
        chunks.append(
            f"{qid} {cond} | expected={j(nobel_q[qid]['answer'])} | raw_output={j(rec['raw_output'])} | "
            f"matched_aliases={j(ev['matched_aliases'])} | matched_distractors={j(ev['matched_distractors'])}"
        )
    alt = {}
    for cond in "ABCD":
        correct = sum(1 for q in nobel_q if by_item[q][cond]["evaluation"]["status"] == "correct")
        alt[cond] = correct - sum(1 for qid, c in lenient if c == cond)
    chunks.append(f"if a reader scored all six as not correct, accuracy would be: A {alt['A']}/96, B {alt['B']}/96, C {alt['C']}/96, D {alt['D']}/96")

    truncated = [r for r in nobel_raw if r["generation"]["metadata"].get("finish_reason") == "length"]
    chunks.append(sub_banner(f"8.7 Free-form outputs cut at the token limit (finish_reason=length): {len(truncated)} records"))
    for rec in truncated:
        chunks.append(
            f"{rec['question_id']} {rec['condition']} | status={rec['evaluation']['status']} | max_tokens={rec['max_tokens']} | "
            f"raw_output={j(rec['raw_output'])}"
        )

    chunks.append(sub_banner("8.8 All non-correct outputs in the three general-knowledge hosted runs (20 records)"))
    general_specs = [
        ("pilot_qwen3_32b", "data/questions.json", "results/raw_outputs/pilot_qwen3_32b.jsonl"),
        ("challenge_qwen3_32b", "data/challenge_questions.json", "results/raw_outputs/challenge_qwen3_32b.jsonl"),
        ("hard_qwen3_32b", "data/hard_questions.json", "results/raw_outputs/hard_qwen3_32b.jsonl"),
    ]
    general_bad_total = 0
    for run_name, dspath, rawpath in general_specs:
        ds = {q["id"]: q for q in load_json(ROOT / dspath)["questions"]}
        records = load_jsonl(ROOT / rawpath)
        bad = [r for r in records if r["evaluation"]["status"] != "correct"]
        general_bad_total += len(bad)
        chunks.append(f"-- {run_name}: {len(bad)} non-correct of {len(records)}")
        for rec in bad:
            q = ds[rec["question_id"]]
            ev = rec["evaluation"]
            extra = ""
            if rec["condition"] == "D":
                extra = (
                    f" | option_order={j(ev.get('option_order'))} | correct_option_letter={ev.get('correct_option_letter')} | "
                    f"selected_option={j(ev.get('selected_option'))} | parse_method={ev.get('parse_method')}"
                )
            chunks.append(
                f"  {rec['question_id']} {rec['condition']} | question={j(q['direct_question'])} | expected={j(q['answer'])} | "
                f"raw_output={j(rec['raw_output'])} | status={ev['status']} | reason={ev['reason']} | "
                f"matched_distractors={j(ev['matched_distractors'])} | finish_reason={rec['generation']['metadata'].get('finish_reason')}{extra}"
            )
    chunks.append(f"Total non-correct general-set outputs: {general_bad_total}")

    chunks.append(sub_banner("8.9 Record-level difference between Nobel v1.0.0 (archive) and v1.0.1 (final) runs"))
    diff_count = 0
    for rec in nobel_raw:
        old = old_by_key[(rec["question_id"], rec["condition"])]
        raw_changed = old["raw_output"] != rec["raw_output"]
        status_changed = old["evaluation"]["status"] != rec["evaluation"]["status"]
        if raw_changed or status_changed:
            diff_count += 1
            chunks.append(
                f"{rec['question_id']} {rec['condition']} | raw_changed={raw_changed} | status_changed={status_changed} | "
                f"old_status={old['evaluation']['status']} | new_status={rec['evaluation']['status']}"
            )
            chunks.append(f"  old_raw_output={j(old['raw_output'])}")
            chunks.append(f"  new_raw_output={j(rec['raw_output'])}")
    chunks.append(f"Records with any raw-output or status difference: {diff_count} of 384")

    chunks.append(sub_banner("8.10 Verdict of the manual audit of failure outputs (summary of Part 2 files)"))
    chunks.append(
        """- All 42 condition-A strict-incorrect outputs were inspected against expected laureate and aliases;
  none contains the correct laureate in any name form. They are wrong laureates, wrong-year associations,
  multi-name guesses, or false "not awarded" statements. One (nl_021 A) is a 32-token truncation mid-sentence:
  "Rosalind Franklin did not win the Nobel Prize in Physiology or Medicine in 1914. The 1914 prize was awarded to Robert"
  (cut before "Bárány"); its B output is also incorrect, its C and D outputs are correct.
- All 17 condition-D strict-incorrect outputs were parsed from explicit option letters that point to a listed
  distractor; none is an option-parsing artifact. Two are letter-only ('C.' for nl_081, 'A.' for nl_087).
- Six correct-scored free-form outputs name the accepted alias alongside an unlisted second laureate (8.6);
  the frozen evaluator accepts them because the accepted alias is present with no listed distractor and no negation.
- Fourteen free-form outputs hit the 32-token limit (4 A, 8 B, 2 C); 12 scored incorrect and 2 scored correct
  (nl_034 A and B, where the accepted alias appears before the cut in a sentence that identifies it as the winner).
"""
    )

    # --- Part 2 ---
    chunks.append(banner("PART 2: EXISTING AUDIT TEXT FILES FROM results/dev_screening/ (VERBATIM, LABELED)"))
    for relpath, label in AUDIT_TEXT_SPECS:
        path = ROOT / relpath
        chunks.append(banner(f"{relpath} | {label}"))
        chunks.append(f"sha256: {sha256_file(path)}")
        chunks.append(path.read_text(encoding="utf-8").rstrip("\n"))
    write("08_AUDITS_ALL.txt", "\n".join(chunks))


# --------------------------------------------------------------------------
# 09: source code
# --------------------------------------------------------------------------

CODE_FILES = [
    "config.yaml",
    "requirements.txt",
    ".gitignore",
    "src/__init__.py",
    "src/dataset.py",
    "src/prompt_conditions.py",
    "src/evaluation.py",
    "src/model.py",
    "src/analysis.py",
    "experiments/run_experiment.py",
    "experiments/analyze_results.py",
    "experiments/build_nobel_dataset.py",
    "experiments/audit_nobel_dataset.py",
    "experiments/screen_candidates.py",
    "tests/conftest.py",
    "tests/test_dataset.py",
    "tests/test_prompts.py",
    "tests/test_evaluation.py",
    "tests/test_analysis.py",
    "tests/test_model.py",
    "tests/test_challenge_dataset.py",
    "tests/test_nobel_dataset.py",
]


def build_source_code() -> None:
    chunks = [
        banner("09: SOURCE CODE, CONFIGURATION, REQUIREMENTS (VERBATIM)"),
        "config.yaml contains no API key; the key is read at runtime from PILOT_API_KEY or the api_key_file path.",
    ]
    for relpath in CODE_FILES:
        path = ROOT / relpath
        chunks.append(banner(f"{relpath} | sha256: {sha256_file(path)}"))
        chunks.append(path.read_text(encoding="utf-8").rstrip("\n"))
    write("09_SOURCE_CODE.txt", "\n".join(chunks))


# --------------------------------------------------------------------------
# 10: provenance and manifests
# --------------------------------------------------------------------------

MANIFEST_FILES = [
    "results/raw_outputs/pilot_qwen3_32b_manifest.json",
    "results/raw_outputs/challenge_qwen3_32b_manifest.json",
    "results/raw_outputs/hard_qwen3_32b_manifest.json",
    "results/raw_outputs/nobel_qwen3_32b_manifest.json",
    "results/dev_screening/nobel_v1_0_0_archive/nobel_qwen3_32b_manifest.json",
    "results/fallback_local_qwen2_5_0_5b/raw_outputs/fallback_local_qwen2_5_0_5b_manifest.json",
    "results/smoke_test/raw_outputs/smoke_local_2q_manifest.json",
]

CONSISTENCY_RUNS = [
    ("pilot_qwen3_32b", "results/raw_outputs/pilot_qwen3_32b.jsonl", "results/metrics/pilot_qwen3_32b_summary.json", "data/questions.json"),
    ("challenge_qwen3_32b", "results/raw_outputs/challenge_qwen3_32b.jsonl", "results/metrics/challenge_qwen3_32b_summary.json", "data/challenge_questions.json"),
    ("hard_qwen3_32b", "results/raw_outputs/hard_qwen3_32b.jsonl", "results/metrics/hard_qwen3_32b_summary.json", "data/hard_questions.json"),
    ("nobel_qwen3_32b", "results/raw_outputs/nobel_qwen3_32b.jsonl", "results/metrics/nobel_qwen3_32b_summary.json", "data/nobel_questions.json"),
]

SKIP_DIRS = {".venv", ".pytest_cache", "__pycache__", "review_bundle", ".git"}


def build_provenance() -> None:
    chunks = [banner("10: PROVENANCE, MANIFESTS, HASHES, CONSISTENCY CHECKS, ENVIRONMENT, TESTS")]

    chunks.append(banner("10.1 RUN MANIFESTS (PRETTY-PRINTED IN FULL)"))
    for relpath in MANIFEST_FILES:
        path = ROOT / relpath
        chunks.append(banner(f"{relpath} | sha256 of manifest file: {sha256_file(path)}"))
        chunks.append(json.dumps(load_json(path), ensure_ascii=False, indent=2))
    chunks.append(
        "\nNote: the pooled file results/raw_outputs/pooled_200_qwen3_32b.jsonl (800 records) is a byte concatenation of "
        "pilot, challenge, and hard raw JSONL files and has no manifest.\n"
    )

    chunks.append(banner("10.2 FILE HASHES (COMPUTED NOW)"))
    hash_paths = [
        "data/questions.json",
        "data/challenge_questions.json",
        "data/hard_questions.json",
        "data/nobel_questions.json",
        "results/raw_outputs/pilot_qwen3_32b.jsonl",
        "results/raw_outputs/challenge_qwen3_32b.jsonl",
        "results/raw_outputs/hard_qwen3_32b.jsonl",
        "results/raw_outputs/pooled_200_qwen3_32b.jsonl",
        "results/raw_outputs/nobel_qwen3_32b.jsonl",
        "results/dev_screening/nobel_v1_0_0_archive/nobel_qwen3_32b.jsonl",
        "results/dev_screening/county_candidates.json",
        "results/dev_screening/county_screen.jsonl",
        "results/dev_screening/nobel_candidates.json",
        "results/dev_screening/nobel_screen.jsonl",
        "results/dev_screening/nobel_laureates_raw.json",
        "results/dev_screening/nobel_audit.txt",
        "results/dev_screening/nobel_dataset_audit.txt",
        "results/dev_screening/nobel_failure_review.txt",
        "results/dev_screening/nobel_examples_review.txt",
        "results/dev_screening/nobel_final_audit.txt",
        "results/dev_screening/nobel_summary_dump.txt",
        "results/dev_screening/nobel_Acorrect_otherwrong_audit.txt",
        "results/dev_screening/nobel_noncorrect_audit.txt",
    ]
    for relpath in hash_paths:
        path = ROOT / relpath
        chunks.append(f"{sha256_file(path)}  {relpath}  ({path.stat().st_size} bytes)")
    chunks.append("\nArchive hashes.txt (recorded when the v1.0.0 artifacts were archived at 12:51 UTC, before the rerun) is reproduced verbatim:")
    chunks.append((DEV / "nobel_v1_0_0_archive/hashes.txt").read_text(encoding="utf-8").rstrip("\n"))
    chunks.append(
        """Archive hashes.txt caveat: its second path line was the state of results/raw_outputs/nobel_qwen3_32b.jsonl at
archive time. After the rerun on dataset v1.0.1, results/raw_outputs/nobel_qwen3_32b.jsonl has hash
4ab40cb1b836894894a47d7e74877b2c541bc61fe7f78a21e7992d330bbff67d, while the archived v1.0.0 copy
results/dev_screening/nobel_v1_0_0_archive/nobel_qwen3_32b.jsonl retains hash
fc9fd31fb2903dd50bbcd92dea7ba03e7e80f54f424d436e96a01a0b0f8aab85 (matching the archive line).
The archive manifest records the v1.0.0 dataset hash 80970b3000a070efd38ab8318d46535c4ec23a923d79d2713835e763e934aeb0;
the current data/nobel_questions.json is v1.0.1 with hash 8478b0207fe85305a1b01ccfd8d77a9a408596cc4ad8a2de334f91f39f9ebbe0.
"""
    )

    chunks.append(banner("10.3 CONSISTENCY CHECKS RECOMPUTED FROM RAW RECORDS VS SUMMARY JSON AND MANIFESTS"))
    for run_name, rawpath, sumpath, dspath in CONSISTENCY_RUNS:
        records = load_jsonl(ROOT / rawpath)
        summary = load_json(ROOT / sumpath)
        manifest = load_json(ROOT / RAW / f"{run_name}_manifest.json")
        dataset_file = ROOT / dspath
        keys = [(r["question_id"], r["condition"]) for r in records]
        chunks.append(f"-- {run_name}")
        chunks.append(f"  raw records: {len(records)} | unique (question_id, condition): {len(set(keys))} | duplicates: {len(keys)-len(set(keys))}")
        chunks.append(f"  manifest n_records_written: {manifest.get('n_records_written')} | manifest status: {manifest.get('status')}")
        chunks.append(f"  manifest dataset sha: {manifest['dataset'].get('sha256')} | current dataset sha: {sha256_file(dataset_file)} | match: {manifest['dataset'].get('sha256') == sha256_file(dataset_file)}")
        times = sorted(r["timestamp_utc"] for r in records)
        chunks.append(f"  raw timestamps: first {times[0]} | last {times[-1]} | manifest started {manifest.get('started_utc')} finished {manifest.get('finished_utc')}")
        for cond in "ABCD":
            counts = Counter(r["evaluation"]["status"] for r in records if r["condition"] == cond)
            overall = summary["overall"][cond]
            ok = (
                counts.get("correct", 0) == overall["correct"]
                and counts.get("incorrect", 0) == overall["incorrect"]
                and counts.get("needs_review", 0) == overall["needs_review"]
                and sum(counts.values()) == overall["n"]
            )
            chunks.append(
                f"  {cond}: raw {dict(sorted(counts.items()))} | summary correct={overall['correct']} incorrect={overall['incorrect']} "
                f"needs_review={overall['needs_review']} n={overall['n']} | match: {ok}"
            )
    pooled = load_jsonl(RAW / "pooled_200_qwen3_32b.jsonl")
    pooled_keys = {(r["question_id"], r["condition"]) for r in pooled}
    chunks.append(f"-- pooled_200_qwen3_32b: raw records {len(pooled)} | unique (question_id, condition) {len(pooled_keys)}")
    chunks.append(
        "  byte-concatenation check: "
        + str(
            (RAW / "pooled_200_qwen3_32b.jsonl").read_bytes()
            == b"".join((RAW / f"{n}.jsonl").read_bytes() for n in ["pilot_qwen3_32b", "challenge_qwen3_32b", "hard_qwen3_32b"])
        )
    )

    chunks.append(banner("10.4 ENVIRONMENT (FROM FINAL NOBEL MANIFEST)"))
    env = load_json(RAW / "nobel_qwen3_32b_manifest.json")["environment"]
    chunks.append(json.dumps(env, ensure_ascii=False, indent=2))
    chunks.append(f"interpreter running this bundle script: {sys.version}")
    chunks.append(f"executable: {sys.executable}")

    chunks.append(banner("10.5 UNIT TEST RUN (pytest -q, executed while building this bundle)"))
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=600,
    )
    chunks.append(f"exit code: {proc.returncode}")
    chunks.append(proc.stdout.rstrip("\n"))
    if proc.stderr.strip():
        chunks.append("[stderr]")
        chunks.append(proc.stderr.rstrip("\n"))

    chunks.append(banner("10.6 FULL PROJECT FILE INVENTORY (SIZE, SHA-256; EXCLUDES .venv, __pycache__, .pytest_cache, review_bundle)"))
    entries = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS for part in path.relative_to(ROOT).parts):
            continue
        entries.append((rel(path), path.stat().st_size, sha256_file(path)))
    for relpath, size, digest in entries:
        chunks.append(f"{digest}  {size:>10}  {relpath}")
    chunks.append(f"total files listed: {len(entries)}")
    write("10_PROVENANCE_AND_MANIFESTS.txt", "\n".join(chunks))


# --------------------------------------------------------------------------
# 11: docs
# --------------------------------------------------------------------------

DOC_FILES = ["README.md", "REPORT.md", "limitations.md", "data/README.md", "results/README.md"]


def build_docs() -> None:
    chunks = [banner("11: PROJECT DOCUMENTATION FILES (VERBATIM)")]
    for relpath in DOC_FILES:
        path = ROOT / relpath
        chunks.append(banner(f"{relpath} | sha256: {sha256_file(path)}"))
        chunks.append(path.read_text(encoding="utf-8").rstrip("\n"))
    write("11_DOCS_CONCATENATED.txt", "\n".join(chunks))


# --------------------------------------------------------------------------
# 12: logs
# --------------------------------------------------------------------------

LOG_FILES = [
    "results/primary_run.log",
    "results/challenge_run.log",
    "results/hard_run.log",
    "results/nobel_run.log",
    "results/fallback_local_qwen2_5_0_5b_run.log",
    "results/dev_screening/build_nobel.log",
    "results/dev_screening/nobel_dryrun.log",
]


def build_logs() -> None:
    chunks = [banner("12: RUN AND BUILD CONSOLE LOGS (VERBATIM)")]
    for relpath in LOG_FILES:
        path = ROOT / relpath
        chunks.append(banner(f"{relpath} | sha256: {sha256_file(path)}"))
        chunks.append(path.read_text(encoding="utf-8", errors="replace").rstrip("\n"))
    write("12_RUN_LOGS.txt", "\n".join(chunks))


# --------------------------------------------------------------------------
# 14: bundle hashes
# --------------------------------------------------------------------------

def build_bundle_hashes() -> None:
    lines = [
        banner("14: BUNDLE FILE HASHES AND SIZES"),
        "SHA-256 and byte size of every file in review_bundle/ except this file. Computed after all other files were written.",
        "",
    ]
    for path in sorted(OUT.glob("*.txt")):
        if path.name == "14_BUNDLE_FILE_HASHES.txt":
            continue
        lines.append(f"{sha256_file(path)}  {path.stat().st_size:>10}  {path.name}")
    path = OUT / "14_BUNDLE_FILE_HASHES.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {path.name}: {path.stat().st_size} bytes")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    build_datasets()
    build_screening()
    build_summaries()
    build_per_item()
    build_raw_general()
    build_audits()
    build_source_code()
    build_provenance()
    build_docs()
    build_logs()
    build_bundle_hashes()


if __name__ == "__main__":
    main()
