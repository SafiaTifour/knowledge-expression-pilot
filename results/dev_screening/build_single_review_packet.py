"""Build REVIEW_PACKET_SINGLE.txt: one condensed plain-text file for independent review.

Reads existing project artifacts (datasets, raw output JSONL files, screening
JSONL files, summary JSON files, per-item CSVs) and writes a single UTF-8 file
at the project root. No model calls and no network access. Every quoted raw
output is complete; nothing in the data is abbreviated.
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from build_review_bundle import NOBEL_SCREEN_MANUAL_CORRECT, j, load_json, load_jsonl, sha256_file  # noqa: E402

OUT = ROOT / "REVIEW_PACKET_SINGLE.txt"
METRICS = ROOT / "results/metrics"
RAW = ROOT / "results/raw_outputs"
DEV = ROOT / "results/dev_screening"

EXPECTED_HASHES = {
    "data/questions.json": "52db0e1f12da37a8acb479e03a99f2b3677880e2b2ece35a221dfbfe1a1f81e5",
    "data/challenge_questions.json": "4eba8a6a980fb38815428bbbd1dd5ca313870b4d190040d748ff20c24791b901",
    "data/hard_questions.json": "840c99e5ccdf095b730f351f0cab069e45777e5a9110f0daeda3768f6299d5b0",
    "data/nobel_questions.json": "8478b0207fe85305a1b01ccfd8d77a9a408596cc4ad8a2de334f91f39f9ebbe0",
    "results/raw_outputs/pilot_qwen3_32b.jsonl": "3fbbcf5619bd1dbc8e5a1036ac3b9329537efc1d4e05a683cef1960c3d2e31e4",
    "results/raw_outputs/challenge_qwen3_32b.jsonl": "a22855b8bf3bab468fdb864a4cdc5e2447f1d6622d171b5fa8c30fc996ba9e32",
    "results/raw_outputs/hard_qwen3_32b.jsonl": "ccdd8d663eae992d355d112710dddc0face69cd95e2a9d30e5e2010bf47259c2",
    "results/raw_outputs/nobel_qwen3_32b.jsonl": "4ab40cb1b836894894a47d7e74877b2c541bc61fe7f78a21e7992d330bbff67d",
    "results/dev_screening/nobel_v1_0_0_archive/nobel_qwen3_32b.jsonl": "fc9fd31fb2903dd50bbcd92dea7ba03e7e80f54f424d436e96a01a0b0f8aab85",
}
DATASET_V1_0_0_SHA = "80970b3000a070efd38ab8318d46535c4ec23a923d79d2713835e763e934aeb0"

LENIENT = (("nl_012", "C"), ("nl_035", "A"), ("nl_035", "B"), ("nl_035", "C"), ("nl_051", "B"), ("nl_079", "B"))
LENIENT_SET = set(LENIENT)
COMPARE_ORDER = ("A_vs_B", "A_vs_C", "A_vs_D", "B_vs_C", "B_vs_D", "C_vs_D")
CAT_DISPLAY = (
    ("physics", "Physics"),
    ("chemistry", "Chemistry"),
    ("medicine", "Physiology or Medicine"),
    ("literature", "Literature"),
    ("peace", "Peace"),
    ("economics", "Economic Sciences"),
)
COND_NAMES = {"A": "direct_qa", "B": "paraphrase_qa", "C": "cloze", "D": "multiple_choice"}


def banner(title: str) -> str:
    return "\n" + "=" * 100 + "\n" + title + "\n" + "=" * 100 + "\n"


def sub(title: str) -> str:
    return "\n" + "-" * 100 + "\n" + title + "\n" + "-" * 100 + "\n"


def fp(p: float) -> str:
    if p >= 0.9995:
        return "1.000"
    if p >= 0.01:
        return f"{p:.3f}"
    return f"{p:.3g}"


def fs(x: float) -> str:
    v = round(x * 100.0, 1)
    if v == 0:
        return "0.0"
    return f"{v:+.1f}"


def f1(x: float) -> str:
    return f"{x:.1f}"


# --------------------------------------------------------------------------
# data loading + global assertions
# --------------------------------------------------------------------------

def check_hash(relpath: str) -> str:
    digest = sha256_file(ROOT / relpath)
    assert digest == EXPECTED_HASHES[relpath], (relpath, digest)
    return digest


def load_nobel():
    questions = {q["id"]: q for q in load_json(ROOT / "data/nobel_questions.json")["questions"]}
    assert len(questions) == 96
    records = load_jsonl(RAW / "nobel_qwen3_32b.jsonl")
    assert len(records) == 384
    by = defaultdict(dict)
    for rec in records:
        by[rec["question_id"]][rec["condition"]] = rec
    assert len(by) == 96 and all(set(v) == set("ABCD") for v in by.values())
    return questions, records, by


# --------------------------------------------------------------------------
# S0: header
# --------------------------------------------------------------------------

def build_header() -> str:
    return (
        "=" * 100 + "\n"
        "SINGLE-FILE REVIEW PACKET: KNOWLEDGE EXPRESSION PILOT (CONDENSED FOR INDEPENDENT REVIEW)\n"
        + "=" * 100 + "\n"
        "Project : Decomposing World Knowledge in Language Models: Investigating the\n"
        "          Relationship Between Knowledge Representation and Expression\n"
        "          (behavioral evaluation pilot; working directory C:\\Users\\user\\Desktop\\knowsvsnot)\n"
        "Date of all reported work: 2026-12-17 (UTC).\n"
        "Builder : results/dev_screening/build_single_review_packet.py, generated from the\n"
        "          project artifacts with no model calls and no network access.\n"
        "Secrets : this file contains no API key or other secret. The key is read at\n"
        "          runtime from the environment variable PILOT_API_KEY or a file outside\n"
        "          the repository and is never written into results, logs, or docs.\n"
        "\n"
        "Why this file: a single condensed version of the 17-file review bundle\n"
        "(review_bundle/, about 5.3 MB). It contains only the material needed to verify\n"
        "and critique the reported claims. Omitted as not needed for review: full prompt\n"
        "messages and latency/API metadata per record (only key fields are shown), source\n"
        "code and tests (except the statistics functions reproduced verbatim in S9), run\n"
        "logs, figures, verbatim documentation, the full item text of\n"
        "the 200 general-knowledge questions (all 20 non-correct outputs are included;\n"
        "every other record is strict correct), and historical local-model runs. Those\n"
        "are in the full bundle if\n"
        "requested. Nothing that is included is truncated or abbreviated.\n"
        "\n"
        "CONTENTS\n"
        "  S1  Study, model, prompts, evaluator, statistics, revision history,\n"
        "      offline validity audit and its summary\n"
        "  S2  Headline results: Nobel final run (accuracy, recovery, patterns, paired\n"
        "      comparisons, per-category, sensitivity, interpretation)\n"
        "  S3  Reviewer checklist: claims C1-C14, verification tasks B1-B8, critique\n"
        "      questions Q1-Q8, deliverable requested\n"
        "  S4  Nobel final run item by item: all 96 items x 4 conditions, raw outputs\n"
        "  S5  Nobel audits: compact audit tables, lenient outputs, truncations,\n"
        "      v1.0.0 to v1.0.1 record diff, archive caveat, written audit verdict\n"
        "  S6  Screening: method, all 48 Nobel + 40 county rows, exclusion check\n"
        "  S7  General-knowledge hosted runs: tables, recovery, paired comparisons,\n"
        "      per-domain counts, all 20 non-correct outputs\n"
        "  S8  Limitations, disclosures, environment\n"
        "  S9  Statistics reproduction appendix: verbatim functions from src/analysis.py\n"
        "      (Wilson interval, status matrix, exact McNemar, paired bootstrap, Holm)\n"
        "      and a standalone driver that recomputes the Nobel tables\n"
        "\n"
        "LABELS: FINAL = authoritative artifact used in REPORT.md. SUPERSEDED = Nobel\n"
        "v1.0.0 run and derived audits, kept for transparency only. HISTORICAL = local\n"
        "CPU pipeline-validation runs, not evidence for the research question.\n"
        "\n"
        "HOW TO READ TABLES: counts are correct/n unless stated. 95% CIs are Wilson score\n"
        "intervals unless stated as bootstrap. Discordant pairs are shown as (first\n"
        "correct, second incorrect) / (first incorrect, second correct). Status letters\n"
        "in pattern strings are C = correct, I = incorrect (no needs_review occurred).\n"
        "Per-item raw outputs are JSON string literals, so quotes inside outputs appear\n"
        "escaped; diacritics and spacing are exact.\n"
    )


# --------------------------------------------------------------------------
# S1: study description
# --------------------------------------------------------------------------

def build_s1(nobel_q) -> str:
    q_sha = check_hash("data/questions.json")
    c_sha = check_hash("data/challenge_questions.json")
    h_sha = check_hash("data/hard_questions.json")
    n_sha = check_hash("data/nobel_questions.json")
    p_sha = check_hash("results/raw_outputs/pilot_qwen3_32b.jsonl")
    c_raw = check_hash("results/raw_outputs/challenge_qwen3_32b.jsonl")
    h_raw = check_hash("results/raw_outputs/hard_qwen3_32b.jsonl")
    n_raw = check_hash("results/raw_outputs/nobel_qwen3_32b.jsonl")
    a_raw = check_hash("results/dev_screening/nobel_v1_0_0_archive/nobel_qwen3_32b.jsonl")
    arch_manifest = load_json(DEV / "nobel_v1_0_0_archive/nobel_qwen3_32b_manifest.json")
    assert arch_manifest["dataset"]["sha256"] == DATASET_V1_0_0_SHA
    assert arch_manifest["dataset"]["version"] == "1.0.0"
    pooled_path = RAW / "pooled_200_qwen3_32b.jsonl"
    pooled_concat = pooled_path.read_bytes() == b"".join(
        (RAW / f"{n}.jsonl").read_bytes() for n in ("pilot_qwen3_32b", "challenge_qwen3_32b", "hard_qwen3_32b")
    )
    assert pooled_concat
    pooled_sha = sha256_file(pooled_path)
    parts = [
        banner("S1. STUDY, MODEL, PROMPTS, EVALUATOR, STATISTICS, REVISION HISTORY"),
        "\n1.1 Research question and design\n"
        "Research question: When a language model fails to answer a factual question\n"
        "under direct questioning, can alternative task formulations enable it to express\n"
        "the correct information?\n"
        "\n"
        "Within-item, four conditions on the same model and the same facts:\n"
        '  A Direct QA       system: "Answer the question with a short, direct answer. Do not explain."\n'
        '                    user: the direct question, e.g. "Who won the Nobel Prize in Physics in 1905?"\n'
        '  B Paraphrase QA   same system prompt as A; user: a paraphrased question, e.g.\n'
        '                    "Who was awarded the Nobel Prize in Physics in 1905?"\n'
        '  C Cloze           system: "Complete the sentence with the missing word or phrase.\n'
        '                    Reply with only the missing text. Do not explain."\n'
        '                    user: a declarative sentence with exactly one blank "____", e.g.\n'
        '                    "The Nobel Prize in Physics in 1905 was awarded to ____."\n'
        '  D Multiple choice system: "Choose the single best answer. Reply with only the\n'
        '                    letter of the correct option. Do not explain."\n'
        '                    user: the direct question, a blank line, then four lines\n'
        '                    "A. <option>" through "D. <option>" in a deterministic per-question order.\n'
        "Only the question wording differs between A and B (same system instruction), so\n"
        "the paraphrase contrast is not confounded with a system-prompt change.\n"
        "\n"
        "Nobel item templates (programmatically verified for all 96 items shown in S4):\n"
        '  direct question (A; also the stem of D): "Who won the Nobel Prize in {category} in {year}?"\n'
        '  paraphrase (B): "Who was awarded the Nobel Prize in {category} in {year}?"\n'
        '  cloze (C): "The Nobel Prize in {category} in {year} was awarded to ____."\n'
        "\n"
        "Decoding (identical for every hosted run): temperature=0.0, top_p=1.0,\n"
        'seed=20261217, chat_template_kwargs {"enable_thinking": false} (Qwen3 thinking\n'
        "mode disabled), max_tokens=32 for A/B/C and 16 for D, stream=false, sequential\n"
        "requests on a shared server (request_timeout_s=300, max_retries=2,\n"
        "retry_backoff_s=2.0; the runner resumes from already written records).\n"
        "\n"
        "Multiple-choice option order: options = [answer, *three distractors] shuffled by\n"
        "Python random.Random(s) where\n"
        '  s = int.from_bytes(sha256(f"20261217:D:{question_id}").digest()[:8], "big").\n'
        "Deterministic per question and independent of the model. For every Nobel item,\n"
        "S4 shows the exact shuffled options list, the correct position, and the position\n"
        "parsed from the model output (e.g. key L(i) = letter L at 0-based index i).\n",

        "\n1.2 Model and endpoint\n"
        "Hosted OpenAI-compatible endpoint: a shared vLLM server reached through an\n"
        "ephemeral Cloudflare quick tunnel, base URL\n"
        "https://patch-garbage-reload-relevance.trycloudflare.com/v1 (recorded in config\n"
        "and manifests; the URL changes if the tunnel restarts). Endpoint model id:\n"
        '"agent-model". Operator-provided metadata (recorded in config.yaml and manifests;\n'
        "NOT independently verified): weights Qwen/Qwen3-32B at revision\n"
        "9216db5781bf21249d130ec9da846c4624c16137, fp8; vLLM 0.34.0 with max-model-len\n"
        "12288, max-num-seqs 4, TP 1; supports seed, top_p, temperature, max_tokens;\n"
        'returned system_fingerprint "vllm-0.34.0-82d1dfa4".\n'
        'Credential handling: the key is read at runtime from environment variable\n'
        "PILOT_API_KEY, or from the file path given by api_key_file (~/.informed_pcg_api_key)\n"
        'when the variable is unset, and sent as "Authorization: Bearer <key>". The key is\n'
        "never stored in config.yaml, code, logs, manifests, results, or documentation;\n"
        "manifests redact the key path. Requests were sequential to keep load on the shared\n"
        "server light.\n",

        "\n1.3 Datasets and runs\n"
        "Three author-curated general-knowledge sets (not independently verified):\n"
        "  data/questions.json           v1.2.0  60 items (15/domain)  sha256 " + q_sha + "\n"
        "  data/challenge_questions.json v1.1.0  60 items (15/domain)  sha256 " + c_sha + "\n"
        "  data/hard_questions.json      v1.2.0  80 items (20/domain)  sha256 " + h_sha + "\n"
        "Nobel niche set built programmatically from the official Nobel Prize API:\n"
        "  data/nobel_questions.json     v1.0.1  96 items (16/category) sha256 " + n_sha + "\n"
        "Each item has id, domain, direct_question, paraphrase_question, cloze_statement,\n"
        "answer, aliases, distractors, source. The loader validates required fields,\n"
        "uniqueness, three distractors distinct from the answer and from each other,\n"
        "alias/distractor disjointness, and exactly one cloze blank.\n"
        "Raw output files (UTF-8 JSONL; one record per item x condition with exact prompt\n"
        "messages, metadata, exact raw output string, and full evaluation record):\n"
        "  pilot_qwen3_32b        240 recs  2026-12-17T11:16:51Z to 11:18:50Z  sha256 " + p_sha + "\n"
        "  challenge_qwen3_32b    240 recs  2026-12-17T11:18:53Z to 11:21:00Z  sha256 " + c_raw + "\n"
        "  hard_qwen3_32b         320 recs  2026-12-17T11:21:02Z to 11:24:00Z  sha256 " + h_raw + "\n"
        "  pooled_200_qwen3_32b   800 recs  byte concatenation of the three files above (verified);\n"
        "                          exploratory pooled analysis, no manifest; sha256 " + pooled_sha + "\n"
        "  nobel_qwen3_32b FINAL  384 recs  2026-12-17T11:51:56Z to 11:55:49Z  sha256 " + n_raw + "\n"
        "  nobel v1.0.0 archive   384 recs  2026-12-17T11:44:54Z to 11:49:56Z  sha256 " + a_raw + " (SUPERSEDED)\n"
        'Every final run completed with manifest status "completed", the expected record\n'
        "count, and zero duplicate (question_id, condition) pairs.\n",

        "\n1.4 Evaluator (src/evaluation.py; frozen before all final hosted runs)\n"
        'Normalization: NFKD decomposition and diacritic removal, casefold, "&" to "and",\n'
        'underscore/backtick to space, dotted initialisms collapsed ("U.S." -> "us"),\n'
        'punctuation to space except decimal points with numeric canonicalization\n'
        '("7.0" -> "7"), whitespace collapse, one leading article removed.\n'
        "Free-form conditions A/B/C:\n"
        "  parsed_answer (recorded, cleaned first non-empty line): list markers,\n"
        "  backticks, bold wrappers, surrounding quotes, and a leading \"Answer:\" or\n"
        '  "Option:" prefix removed.\n'
        "  Matching is performed on the normalized FULL raw output (not only on that line).\n"
        "  correct      : the output contains an accepted alias as a whole-word phrase,\n"
        "                 contains no listed distractor for the item, and does not\n"
        "                 locally negate the alias. Reasons: exact_normalized_match\n"
        "                 (normalized output equals an accepted alias) or\n"
        "                 alias_contained_no_distractor.\n"
        "  needs_review : accepted alias plus a listed distractor, or a locally negated\n"
        "                 alias (reasons alias_and_distractor_present /\n"
        "                 alias_present_with_negation).\n"
        "  incorrect    : no accepted alias anywhere in the output (no_alias_match).\n"
        "  Local negation scope: a negation cue counts only if it lies within the four\n"
        "  tokens before the alias; a contrastive marker (but, however, though, although)\n"
        '  in that window resets earlier cues ("not Sydney but Canberra"); right after\n'
        "  the alias a direct predicate such as \"is not the answer\" or \"was incorrect\"\n"
        "  also counts. Sentence predicates elsewhere (for example \"Q does not appear\n"
        "  in the remainder\") do not flip a stated answer into a negation.\n"
        "  accepted answers = canonical answer plus the item's aliases list, all\n"
        "  normalized the same way.\n"
        "Multiple choice D:\n"
        "  Explicit option letters are parsed first (anchored letter patterns, a bare\n"
        '  letter, "A." / "A)" forms, "option X", "choice X", "answer is X"); then\n'
        "  unique exact option-text matches. Conflicting candidates or out-of-range\n"
        "  letters yield needs_review. parse_method (for example explicit_letter),\n"
        "  candidates, selected_letter, selected_option, and selected_index are recorded.\n"
        "  correct if the parsed option equals the correct option; incorrect otherwise.\n"
        "Statuses: correct, incorrect, needs_review. Every analysis counts needs_review\n"
        "as non-correct and reports it separately; strict_correct is recorded as a bool.\n"
        "There were zero needs_review outputs in all final hosted runs.\n",

        "\n1.5 Statistics (src/analysis.py)\n"
        "- Accuracy with 95% Wilson score interval.\n"
        "- Recovery: denominator = items with strict status incorrect under A (A\n"
        "  needs_review excluded; none existed); numerator = items strictly correct under\n"
        '  the alternative. "Any of B/C/D" = strict correct under at least one alternative.\n'
        "- Cross-condition consistency patterns over A,B,C,D (e.g. IIIC = incorrect in A,\n"
        "  B, C and correct in D; no N occurs).\n"
        "- Paired comparisons: difference in strict accuracy in percentage points (first\n"
        "  minus second); 95% percentile bootstrap CI from 10,000 paired resamples of\n"
        "  questions with seed 20261217; exact two-sided McNemar test on discordant pairs;\n"
        "  Holm-Bonferroni step-down adjustment across the six within-run comparisons;\n"
        "  complete-case sensitivity excluding needs_review (identical data here).\n"
        "- Descriptive one-sided exact binomial test of Nobel D accuracy against a 25%\n"
        "  uniform-guessing baseline: p = 6.9e-32 (descriptive only).\n",

        "\n1.6 Revision and provenance disclosures (all applied before the final runs above)\n"
        "- Evaluator revision (before the final hosted runs): changed from exact-match\n"
        "  scoring with needs_review to local alias-containment scoring with local\n"
        "  negation scope and dotted-initialism normalization (\"U.S.\" -> \"us\"), fixing\n"
        '  cases such as "The official currency of Ecuador is the U.S. dollar." and\n'
        "  avoiding false rejections of correct sentences. Frozen afterwards.\n"
        "- General-knowledge dataset revisions after earlier hosted runs exposed ceiling\n"
        "  effects and scoring/validity defects; every affected set was rerun end-to-end:\n"
        '  * data/questions.json v1.1.0 added aliases "Egyptian" and "ancient Egyptian" to\n'
        '    his_02; v1.2.0 reworded four year-answer cloze statements (his_03, his_04,\n'
        '    his_11, his_12) to "in the year ____" because "in ____" also admitted place\n'
        '    completions (a hosted model answered "the North Atlantic Ocean" to\n'
        '    "The RMS Titanic sank in ____.").\n'
        "  * data/challenge_questions.json v1.1.0 applied the same cloze wording fix to\n"
        "    chis_02 and chis_06.\n"
        '  * data/hard_questions.json v1.1.0 reworded hgeo_10 from "Which strait separates\n'
        '    Greenland from northern Canada?" to "Which strait lies between Ellesmere\n'
        '    Island and Greenland?" after "Davis Strait" showed the original wording was\n'
        '    ambiguous; v1.2.0 applied the cloze wording fix to hhis_09 and hhis_10.\n'
        "- Nobel dataset v1.0.0 -> v1.0.1 and full rerun (details in S5.3-S5.5): after the\n"
        "  first run (11:44:54-11:49:56 UTC, 384 records, dataset v1.0.0 sha256\n"
        "  " + DATASET_V1_0_0_SHA + ") an audit found two correct answers scored incorrect\n"
        '  because aliases were missing (nl_012 "Abiy Ahmed"; nl_077 "Hans A. Bethe").\n'
        "  Aliases were added in the builder and the set was rerun on v1.0.1\n"
        "  (11:51:56-11:55:49 UTC). The v1.0.0 run and derived audits are archived and\n"
        "  labeled SUPERSEDED; all results in this packet are v1.0.1.\n"
        "- Historical local CPU runs (smoke_local_2q, 8 records; fallback\n"
        "  Qwen/Qwen2.5-0.5B-Instruct, 240 records, earlier evaluator/dataset revision)\n"
        "  are pipeline validation only, are not comparable results, and are omitted here.\n"
        "- No independent human audit of any dataset item, alias, distractor, or output\n"
        "  score exists. The general sets are author-curated; the Nobel set is generated\n"
        "  from the official API; the failure audits in S5 are the authors' own inspection.\n"
        "- Unit tests: 49 pytest tests passed at full-bundle build time (test code and\n"
        "  logs omitted here; available in the full bundle).\n"
        "- Recovery is behavioral evidence about expression under these prompts, not proof\n"
        "  of internal or parametric knowledge.\n",
    ]

    audit_path = DEV / "nobel_dataset_validity_audit.txt"
    audit_text = audit_path.read_text(encoding="utf-8")
    assert "checks failed: 0" in audit_text
    summary_start = audit_text.index("SUMMARY OF CHECKS")
    summary_end = audit_text.index("PER-ITEM LINES")
    audit_summary = audit_text[summary_start:summary_end].rstrip("\n")
    parts.append(
        "\n1.7 Offline validity audit, selection-effect framing, and open items\n"
        "Audit script: experiments/audit_nobel_dataset.py (no model calls, no network).\n"
        "Audit output: results/dev_screening/nobel_dataset_validity_audit.txt\n"
        "Audit output sha256: " + sha256_file(audit_path) + "\n"
        "The audit checks the 96 items against the cached API response\n"
        "(results/dev_screening/nobel_laureates_raw.json, sha256\n"
        "3b1e43c89aa3ebefc56bc9472c8e4848a52c2961184bc46b646cdfd8fafb3b8c), the\n"
        "candidate pool, and the final raw outputs, and compares the five manual\n"
        "screening name-form corrections with the API names.\n"
        "Summary section of the audit output, verbatim:\n\n"
        + audit_summary + "\n\n"
        "Note on what this audit is: a programmatic comparison against one cached API\n"
        "record and the documented builder rules. It is not a human review, it cannot\n"
        "detect an error in the API itself, and it does not judge whether aliases or item\n"
        "wording read naturally. The per-item audit lines are in the audit output file\n"
        "and in review_bundle/08_OUTPUT_AUDITS_AND_TABLES.txt.\n"
        "\n"
        "Selection-effect framing: the Nobel evaluation set is a difficulty-enriched\n"
        "slice, not a representative sample of Nobel facts. The domain was chosen because\n"
        "a direct-only screen failed on 25/48 = 52.1% of candidates; the evaluation-set\n"
        "direct-failure rate of 42/96 = 43.8% and the recovery rates (same 42-item\n"
        "denominator) are conditional on that selection and do not estimate how often the\n"
        "model fails on Nobel questions or factual questions in general.\n"
        "\n"
        "Offline follow-up checks and remaining open items (December 2026):\n"
        "- Open item 1, condition-D candidate exposure (recognise vs recall; needs\n"
        "  option reorder, confidence, candidates-without-constraint control, option\n"
        "  generation): NOT addressed; needs new model runs. Stated in S8 item 3 and 15.\n"
        "- Open item 2, selection effect of choosing a hard domain: addressed in\n"
        "  framing here, in S8 item 13, in REPORT.md, limitations.md, and README.md; the\n"
        "  underlying design is unchanged.\n"
        "- Open item 3, no independent blind human adjudication of evaluator or\n"
        "  items: NOT addressed; needs a second human annotator. Stated in S8 item 1.\n"
        "- Open item 4, dataset validity for jointly awarded prizes: checked offline\n"
        "  by the audit above (96/96 year-category pairs have exactly one API laureate\n"
        "  entry, counting organisations; 0 shared-prize items; 0 failed checks). This is\n"
        "  a programmatic check against the cached official API record, not human review.\n"
        "- Open item 5, ceiling and post-run revisions in the general-knowledge sets:\n"
        "  disclosed in S1.6 and S7; the sets were not rebuilt.\n"
        "- Reproducibility note, bootstrap code absent from the earlier condensed packet:\n"
        "  addressed by the verbatim statistics appendix in S9.\n"
    )
    return "".join(parts)


# --------------------------------------------------------------------------
# S2: headline results (Nobel)
# --------------------------------------------------------------------------

def nobel_template_parts(item: dict) -> tuple[str, str]:
    m = re.match(r"^Who won the Nobel Prize in (.+) in (\d{4})\?$", item["direct_question"])
    assert m, item["id"]
    category, year = m.groups()
    assert item["paraphrase_question"] == f"Who was awarded the Nobel Prize in {category} in {year}?", item["id"]
    assert item["cloze_statement"] == f"The Nobel Prize in {category} in {year} was awarded to ____.", item["id"]
    return category, year


def build_s2(nobel_q, nobel_records, by) -> str:
    summary = load_json(METRICS / "nobel_qwen3_32b_summary.json")
    manifest = load_json(RAW / "nobel_qwen3_32b_manifest.json")
    n_sha = check_hash("data/nobel_questions.json")
    raw_sha = check_hash("results/raw_outputs/nobel_qwen3_32b.jsonl")

    # recompute status counts and assert they equal summary
    counts = {c: Counter(by[qid][c]["evaluation"]["status"] for qid in nobel_q) for c in "ABCD"}
    for c in "ABCD":
        o = summary["overall"][c]
        assert counts[c].get("correct", 0) == o["correct"]
        assert counts[c].get("incorrect", 0) == o["incorrect"]
        assert counts[c].get("needs_review", 0) == 0 and o["needs_review"] == 0
        assert o["n"] == 96

    lines = [
        banner("S2. HEADLINE RESULTS: NOBEL FINAL RUN (DATASET v1.0.1)"),
        "\n2.1 Accuracy (nobel_qwen3_32b, 96 items x 4 conditions = 384 records)\n"
        "Run times: 2026-12-17T11:51:56Z to 2026-12-17T11:55:49Z; manifest status "
        + str(manifest["status"]) + "; dataset v1.0.1 sha256 " + n_sha + ";\n"
        "raw output sha256 " + raw_sha + "; zero needs_review in every condition.\n"
        "  Condition               Correct/n  Strict accuracy (95% Wilson CI)  Incorrect\n",
    ]
    for c in "ABCD":
        o = summary["overall"][c]
        lines.append(
            f"  {c} {o['condition_name']:<18s} {o['correct']:>3d}/{o['n']:<3d}  "
            f"{f1(o['accuracy_pct'])}% ({f1(o['accuracy_ci_low_pct'])}-{f1(o['accuracy_ci_high_pct'])})"
            f"          {o['incorrect']:>3d}\n"
        )

    # recovery recomputed + asserted
    a_fail = [qid for qid in nobel_q if by[qid]["A"]["evaluation"]["status"] == "incorrect"]
    assert len(a_fail) == 42
    rec_by_alt = {c: [qid for qid in a_fail if by[qid][c]["evaluation"]["status"] == "correct"] for c in "BCD"}
    rec_any = [qid for qid in a_fail if any(by[qid][c]["evaluation"]["status"] == "correct" for c in "BCD")]
    rec_none = [qid for qid in a_fail if all(by[qid][c]["evaluation"]["status"] == "incorrect" for c in "BCD")]
    rec = summary["recovery"]["by_alternative"]
    for c in "BCD":
        assert rec[c]["numerator"] == len(rec_by_alt[c]) and rec[c]["question_ids"] == rec_by_alt[c]
    assert summary["recovery"]["any_alternative"]["numerator"] == len(rec_any)
    assert summary["recovery"]["not_recovered"]["question_ids"] == rec_none
    assert len(rec_none) == 6

    lines.append(
        "\n2.2 Recovery among the 42 strict-direct-QA (condition A) failures\n"
        "Denominator: 42 items strict incorrect under A (no A needs_review). Numerator:\n"
        "strict correct under the alternative. 95% Wilson CIs.\n"
    )
    for c, label in (("B", "Paraphrase"), ("C", "Cloze"), ("D", "Multiple choice")):
        e = rec[c]
        ids = ", ".join(e["question_ids"])
        if c == "D":
            ids = "all A failures except the six in 2.3 and nl_079"
        lines.append(
            f"  {c} {label:<16s} {e['numerator']:>2d}/{e['denominator']:<2d} = {f1(e['rate_pct']):>5s}% "
            f"(95% CI {f1(e['ci_low'] * 100)}-{f1(e['ci_high'] * 100)})  ids: {ids}\n"
        )
    any_e = summary["recovery"]["any_alternative"]
    lines.append(
        f"  Any of B/C/D     {any_e['numerator']:>2d}/{any_e['denominator']:<2d} = {f1(any_e['rate_pct']):>5s}% "
        f"(95% CI {f1(any_e['ci_low'] * 100)}-{f1(any_e['ci_high'] * 100)})  ids: all A failures except the six in 2.3\n"
    )
    lines.append(
        f"  None             {len(rec_none):>2d}/{len(a_fail):<2d} = {len(rec_none)/len(a_fail)*100:>5.1f}%  "
        f"ids: {', '.join(rec_none)}\n"
    )
    lines.append(
        "nl_079 is the only A failure recovered by a free-form alternative (B) without\n"
        "also being recovered by D.\n"
    )

    # 2.3 reverse-direction + all-incorrect
    ad = [
        qid for qid in nobel_q
        if by[qid]["A"]["evaluation"]["status"] == "correct" and by[qid]["D"]["evaluation"]["status"] == "incorrect"
    ]
    assert len(ad) == 10
    for qid in ad:
        ev_d = by[qid]["D"]["evaluation"]
        assert ev_d.get("selected_option") in nobel_q[qid]["distractors"]
        assert ev_d.get("selected_letter") != ev_d.get("correct_option_letter")
    lines.append("\n2.3 All-condition failures and reverse-direction errors\n")
    lines.append("Incorrect under all four conditions (6 items):\n")
    for qid in rec_none:
        category, year = nobel_template_parts(nobel_q[qid])
        lines.append(f"  {qid}: {nobel_q[qid]['answer']} ({category} {year})\n")
    lines.append(
        "Correct under A but incorrect under D (10 items): " + ", ".join(ad) + ".\n"
        "Every one of those D outputs is an explicit option letter pointing to a listed\n"
        "distractor. Examples (exact raw outputs):\n"
        f"  nl_040: A raw={j(by['nl_040']['A']['raw_output'])}; D raw={j(by['nl_040']['D']['raw_output'])}\n"
        f"  nl_026: A raw={j(by['nl_026']['A']['raw_output'])}; D raw={j(by['nl_026']['D']['raw_output'])}\n"
    )

    # 2.4 consistency
    patterns = summary["consistency"]["patterns"]
    recount = Counter("".join(
        "C" if by[qid][c]["evaluation"]["status"] == "correct" else "I" for c in "ABCD"
    ) for qid in nobel_q)
    assert {p["pattern"]: p["count"] for p in patterns} == dict(recount)
    lines.append(
        "\n2.4 Consistency and pairwise agreement\n"
        f"All-correct CCCC {summary['consistency']['all_correct']} ({f1(summary['consistency']['all_correct_pct'])}%), "
        f"all-incorrect IIII {summary['consistency']['all_strict_incorrect']} "
        f"({f1(summary['consistency']['all_strict_incorrect_pct'])}%), consistent outcome "
        f"{summary['consistency']['consistent_outcome_count']} ({f1(summary['consistency']['consistent_outcome_pct'])}%), "
        f"mixed outcome {summary['consistency']['mixed_outcome_count']} ({f1(summary['consistency']['mixed_outcome_pct'])}%), "
        f"{summary['consistency']['distinct_patterns']} distinct patterns.\n"
        "Pattern counts in A,B,C,D order (count and percent of 96):\n"
    )
    lines.append("  " + ", ".join(
        f"{p['pattern']} {p['count']} ({f1(p['count'] / 96 * 100)}%)" for p in patterns
    ) + "\n")
    agr = summary["consistency"]["pairwise_strict_binary_agreement"]
    for key in COMPARE_ORDER:
        a = agr[key]
        lines.append(f"  {key.replace('_vs_', '-')}: {a['agree_count']}/{a['n']} ({f1(a['agreement_pct'])}%)")
    lines.append("\n")

    # 2.5 paired comparisons (recompute discordant counts)
    pc = summary["paired_comparisons"]["comparisons"]
    lines.append("\n2.5 Paired comparisons (difference = first minus second in strict accuracy, pp)\n")
    lines.append("  95% CI from 10,000 paired percentile bootstrap resamples of questions (seed\n")
    lines.append("  20261217); exact two-sided McNemar p; Holm-Bonferroni across the six comparisons.\n")
    lines.append("  Discordant pairs are (first correct, second incorrect)/(first incorrect, second correct).\n")
    lines.append("  Comparison  Difference (pp)  Bootstrap 95% CI       Discordant  Exact p    Holm p\n")
    for key in COMPARE_ORDER:
        e = pc[key]
        first, second = key.split("_vs_")
        n10 = sum(1 for qid in nobel_q if by[qid][first]["evaluation"]["status"] == "correct" and by[qid][second]["evaluation"]["status"] != "correct")
        n01 = sum(1 for qid in nobel_q if by[qid][first]["evaluation"]["status"] != "correct" and by[qid][second]["evaluation"]["status"] == "correct")
        assert n10 == e["n10_first_correct_second_incorrect"]
        assert n01 == e["n01_first_incorrect_second_correct"]
        diff_txt = fs(e["accuracy_difference_first_minus_second"])
        ci_txt = f"[{fs(e['difference_ci_low'])}, {fs(e['difference_ci_high'])}]"
        p_txt = fp(e["mcnemar_exact_p"])
        lines.append(
            f"  {first} vs {second}    {diff_txt:>7s}         {ci_txt:<22s}        "
            f"{n10:>2d} / {n01:<2d}    {p_txt:<9s}  {fp(e['p_adjusted_holm'])}\n"
        )
    lines.append(
        "  Three comparisons survive Holm: A-D, B-D, C-D. A-B, A-C, B-C are not significant.\n"
        "  (REPORT.md rounds these p values: A-D Holm 0.00099, B-D 0.00085, C-D 1.5e-05.)\n"
    )

    # 2.6 per-category
    lines.append("\n2.6 Per-category accuracy (correct out of 16 items per cell)\n")
    lines.append("  Category                A   B   C   D   A failures recovered under any alternative\n")
    for domain, label in CAT_DISPLAY:
        ids = [qid for qid in nobel_q if nobel_q[qid]["domain"] == domain]
        assert len(ids) == 16
        row = {c: sum(1 for qid in ids if by[qid][c]["evaluation"]["status"] == "correct") for c in "ABCD"}
        for c in "ABCD":
            stats = summary["per_domain"][domain][c]
            assert stats["correct"] == row[c] and stats["n"] == 16
        af = [qid for qid in ids if by[qid]["A"]["evaluation"]["status"] == "incorrect"]
        recd = sum(1 for qid in af if any(by[qid][c]["evaluation"]["status"] == "correct" for c in "BCD"))
        lines.append(
            f"  {label:<22s} {row['A']:>3d} {row['B']:>3d} {row['C']:>3d} {row['D']:>3d}   {recd}/{len(af)}\n"
        )
    lines.append(
        "Economic Sciences is the only category where D is below A (11 vs 15). Each cell\n"
        "rests on 16 items; category differences are descriptive and noisy.\n"
    )

    # 2.7 sensitivity
    lenient_alt = {}
    for c in "ABCD":
        base_correct = counts[c].get("correct", 0)
        lenient_alt[c] = base_correct - sum(1 for qid, cc in LENIENT if cc == c)
        for qid, cc in LENIENT:
            if cc == c:
                assert by[qid][c]["evaluation"]["status"] == "correct"
    lines.append(
        "\n2.7 Scoring sensitivity (lenient alias-plus-extra-name outputs)\n"
        "Six correct-scored free-form outputs name the accepted laureate alongside a\n"
        "second, different laureate who is not one of the item's three distractors (listed\n"
        "in S5.1). If a human rater scored all six as not correct, accuracy would be:\n"
        f"  A {lenient_alt['A']}/96, B {lenient_alt['B']}/96, C {lenient_alt['C']}/96, D {lenient_alt['D']}/96 "
        "(D unchanged; A-D gap remains 26.0 pp).\n"
    )

    lines.append(
        "\n2.8 Interpretation stated in REPORT.md (for this model, these 96 items, these prompts)\n"
        "Supported:\n"
        "- With direct QA below ceiling (54/96), alternative formulations differ sharply:\n"
        "  multiple choice recovers 35/42 direct failures (83.3%), while paraphrase and\n"
        "  cloze recover 5/42 (11.9%) and 8/42 (19.0%). A-D, B-D, C-D survive Holm\n"
        "  correction; A, B, and C do not differ detectably.\n"
        "- Most direct failures (25 of 42) take the pattern IIIC: failure in all three\n"
        "  free-form formats combined with a correct multiple-choice choice.\n"
        "- Formulation-dependent performance goes in both directions: 10 items are\n"
        "  correct under direct QA and wrong under multiple choice; in Economic Sciences\n"
        "  multiple choice is below direct QA (11/16 vs 15/16).\n"
        "- Six facts failed under every condition: consistent with the fact being\n"
        "  unavailable under all tested prompts; the experiment cannot distinguish\n"
        "  missing knowledge from a retrieval failure that no condition overcame.\n"
        "Not supported:\n"
        "- Any claim that the model stores these facts parametrically, or that\n"
        "  multiple-choice recovery demonstrates latent/internal knowledge (D exposes\n"
        "  the candidate answers among four same-category names; recognition,\n"
        "  familiarity, or elimination from the option set is not separated from recall).\n"
        "- Any claim that paraphrase or cloze \"do not help\" in general (they recovered\n"
        "  5 and 8 of 42, with wide intervals; one paraphrase and one cloze per fact).\n"
        "- Any claim that direct-QA failure is inherent to the facts (measured once under\n"
        "  greedy decoding; the six all-incorrect items may behave differently under\n"
        "  another prompt or a sampled response).\n"
        "- Any generalization to other models, datasets, prize domains, years, or prompt\n"
        "  wordings, or any inference from a single 16-item category.\n"
    )

    lines.append(
        "\n2.9 General-knowledge hosted runs (summary; full tables and outputs in S7)\n"
        "Pooled exploratory (n=200): A 196/200 (98.0%), B 194/200 (97.0%), C 194/200\n"
        "(97.0%), D 196/200 (98.0%); 4 direct failures (cgeo_09, cgeo_13, hgeo_10,\n"
        "hgeo_18), all recovered by D, 3 by C, 2 by B; no pairwise comparison significant.\n"
    )
    return "".join(lines)


# --------------------------------------------------------------------------
# S3: reviewer checklist
# --------------------------------------------------------------------------

def build_s3() -> str:
    n_raw = check_hash("results/raw_outputs/nobel_qwen3_32b.jsonl")
    a_raw = check_hash("results/dev_screening/nobel_v1_0_0_archive/nobel_qwen3_32b.jsonl")
    return banner("S3. REVIEWER CHECKLIST: CLAIMS, VERIFICATION TASKS, CRITIQUE QUESTIONS, DELIVERABLE") + f"""
You are asked to review a behavioral evaluation pilot for an academic project.
Goal: an independent, evidence-based critique: verify the numbers and claims
against the raw outputs in S4, S6, and S7; inspect the scoring rules and
statistics (S1); judge whether the interpretation (S2.8, S8) is supported; and
flag anything overclaimed, under-specified, or wrong. Everything needed is in
this file; no network access is required. Section labels S1-S9 refer to this
packet. Be adversarial where warranted: the authors' own audit has not been
independently repeated. S1.7 records the offline follow-up checks applied after
an earlier version of this packet.

A. HEADLINE CLAIMS TO VERIFY
C1. The final Nobel run has 384 records (96 items x 4 conditions), completed
    2026-12-17 11:51:56-11:55:49 UTC using dataset v1.0.1, with zero
    needs_review outputs.
    Check: S1.3, S2.1, statuses in S4.
C2. Strict accuracy in the final Nobel run: A 54/96 (56.2%), B 54/96 (56.2%),
    C 50/96 (52.1%), D 79/96 (82.3%).
    Check: recount statuses by condition in S4; compare with S2.1.
C3. Among 42 strict-direct-QA (condition A) failures, recovery is B 5/42,
    C 8/42, D 35/42, any 36/42, none 6/42, with the exact IDs in S2.2.
    Check: identify the 42 A-incorrect items in S4, set alternative statuses,
    recount; compare with S2.2 and S2.3.
C4. Paired comparisons: A-D, B-D, C-D survive Holm; A-B, A-C, B-C do not.
    Check: S2.5; recompute McNemar from discordant counts obtained from S4
    statuses if you wish. Bootstrap CIs use seed 20261217 and 10,000 resamples
    (implementation src/analysis.py, in the full bundle; reproduced verbatim in
    S9 with a standalone driver).
C5. The dominant pattern is IIIC (25/96); 10 items are correct under A and
    incorrect under D; six items fail all four conditions (IDs in S2.3).
    Check: S2.3, S2.4, and the statuses in S4.
C6. Every D failure (17) is an explicit wrong option letter pointing to a listed
    distractor, including letter-only "C." (nl_081 D) and "A." (nl_087 D); none
    is an option-parsing artifact.
    Check: S5.0 table and the corresponding D lines in S4 (correct vs picked
    option, options list, distractors).
C7. None of the 42 A failures contains the correct laureate in any alias form;
    they are genuine wrong answers, except that nl_021 A is cut at the 32-token
    limit mid-sentence while heading toward "Robert Barany".
    Check: A lines in S4 against answer/aliases/distractors; S5.2 truncations.
C8. Six correct-scored free-form outputs name the accepted laureate alongside an
    unlisted second name; if all six are scored not-correct, accuracy is
    A 53/96, B 51/96, C 48/96, D 79/96.
    Check: S5.1; recount after flipping those six statuses in S4.
C9. General-knowledge hosted runs are near ceiling: pooled A 196/200,
    B 194/200, C 194/200, D 196/200; 4 direct failures (cgeo_09, cgeo_13,
    hgeo_10, hgeo_18), all recovered by D; no significant pairwise comparison;
    all 20 non-correct outputs are genuine wrong answers.
    Check: S7 tables, recovery IDs, and all 20 non-correct outputs (every other
    record is strict correct, so item statuses follow).
C10. Screening: county seats 2/40 correct (95.0% failure, rejected); Nobel
    23/48 counted correct after manual inspection (25 failures, 52.1%,
    accepted; five named outputs were counted correct). No evaluated item
    overlaps the screened year-category pairs or laureates.
    Check: S6 rows, summary lines, and exclusion check.
C11. Dataset v1.0.1 differs from archived v1.0.0 only by alias additions
    (nl_012: "Abiy Ahmed" plus variants; nl_077: "Hans A. Bethe"); between
    runs, only nl_012 A/B/C and nl_077 C changed status, and 8 D outputs
    changed verbosity only.
    Check: S5.3-S5.5; S1.3 hashes and archive caveat.
C12. No API key appears anywhere in the project or this packet.
    Check: S1.2 credential handling (the full bundle's config reads the key from
    env/file path only; manifests redact the path; logs contain none). Do not
    expect to find any key value.
C13. The stated interpretation matches the data and the "not supported" list is
    adequate (no claim of parametric/internal knowledge; D is recognition; one
    model; one surface form per condition; no generalization).
    Check: S2.8, S8.
C14. Offline dataset validity audit (S1.7): for all 96 Nobel items the
    (year, category) pair has exactly one laureate entry in the cached official
    API record, counting persons and organisations (96/96, so 0 jointly awarded
    prizes); answers equal the API known name; aliases equal the builder rules;
    distractors satisfy the stated rules; templates are exact; no evaluated item
    overlaps the screening pool; condition D option order, seed, and correct letter
    match a recomputation; 5/5 manual screening corrections contain the API given
    and family name; 0 checks failed. The set is framed as a difficulty-enriched
    evaluation, not a representative sample.
    Check: S1.7 and the items in S4 (spot-check your own knowledge of shared
    prizes too); S8 items 13-14. This audit is programmatic against the cached API
    record, not a human review.

B. SPECIFIC VERIFICATION TASKS (SUGGESTED ORDER)
B1. Dataset sanity (S4): 96 Nobel items, 16 per category; each has one blank in
    the cloze statement (template in S1.1); four distinct options in D (answer
    + 3 distractors); distractors are same-category laureates, not the same
    year, not the same surname; the canonical answer is never a distractor.
    Spot-check 10 items against your own knowledge of Nobel laureates (years
    and categories) and report any wrong fact, including in aliases/distractors.
    For the general-knowledge sets, items are omitted; flag if needed.
B2. Prompt and option-order integrity: A and B use the same system prompt; C
    uses the cloze prompt; D uses the MC prompt (S1.1). In S4, the options list
    for each item must equal random.Random(s).shuffle([answer, *distractors])
    with s = int.from_bytes(sha256("20261217:D:" + question_id)[:8], "big"),
    and correct must be the position of the canonical answer in that list.
    Recompute the shuffle for a few items and compare.
B3. Evaluation integrity: pick any 20 records across conditions from S4 and
    check that the status follows the documented rules in S1.4 (alias
    containment, no listed distractor, no local negation; D letter parsing).
    Pay attention to outputs that contain the right name plus extra text, and
    to outputs cut at max_tokens. List any record whose status you disagree with.
B4. Recovery and recovery-ID consistency: verify that each B/C/D recovered ID
    appears in the 42 A-failure list and is strict-correct in that alternative,
    and that the six "none" IDs are incorrect in all four conditions.
    Check: S2.2, S2.3, S4.
B5. Statistics: check the CI method (Wilson), the McNemar exact p values and
    discordant counts in S2.5, the Holm adjustment, and the bootstrap procedure
    described in S1.5 (resampling of questions, seed 20261217, 10,000
    resamples) and implemented verbatim in S9. Assess whether the descriptive
    one-sided binomial p = 6.9e-32 against 25% is appropriate and clearly
    labeled descriptive.
B6. Screening boundary: verify from S6 that no evaluation item's year and
    category were screened and no screened laureate name appears in the
    evaluation set (recomputed overlaps: 0 pairs, 0 names, 0 aliases). Consider
    whether screening failure rate (52.1%) versus evaluation A-failure rate
    (43.8%) indicates a problem or ordinary sampling variation.
B7. Revision and provenance: check S5.3-S5.5 and the hashes in S1.3 and S1.6.
    The archived hashes.txt was recorded before the rerun; confirm that the
    explanation of the two raw-file hashes matches S5.5: final v1.0.1 raw file
    {n_raw}; archived v1.0.0 raw file {a_raw}. Check that
    final metrics match the v1.0.1 raw file (S4) and not the archived v1.0.0.
B8. Reproducibility: review the seeds, settings, and disclosures in S1/S8 and
    the manifest facts in S2.1/S5.5; consider what would not be bitwise
    reproducible when rerun (shared server, greedy decoding verbosity) and
    whether S8 discloses it adequately. (49 unit tests passed at bundle build
    time; test code and logs are in the full bundle, omitted here.)

C. METHODOLOGICAL QUESTIONS FOR YOUR CRITIQUE
Q1. D-selection confound: condition D gives four same-category names. To what
    extent can the 35/42 D recovery support any statement about knowledge
    representation or expression beyond "recognition among four candidates is
    easier than free recall"? Are there cheaper controls (listed candidates
    without marking one correct, confidence over options, reordered options,
    reversed option positions) that should precede a main study?
Q2. Generalizability and power: single model, 96 items, six categories of 16,
    one paraphrase and one cloze per fact. Which conclusions, if any, survive
    the stated caveats? Is the wide-CI claim about B/C recovery (5/42, 8/42)
    handled honestly?
Q3. Selection effects: the domain was chosen because the model failed 52.1% of
    screened items; the evaluation set is fresh and disjoint. Does this
    selection threaten the recovery estimates? How does choosing the slice
    with failure rate near 40-60% affect the claim that "direct QA fails on
    43.8% of Nobel items"?
Q4. Scoring validity: the deterministic evaluator accepts alias-plus-extra-name
    outputs (six records), treats 12 truncated outputs as incorrect mostly
    because the name never appeared, and relies on first-line parsing only for
    the recorded parsed_answer. Are there statuses you would change? Would a
    blind human adjudication change the A-D gap or the interpretation?
Q5. Statistics: are paired percentile bootstrap CIs plus exact McNemar with
    Holm appropriate here? Is anything overstated given zero needs_review and
    small discordant counts for A-B, A-C, B-C?
Q6. Construct validity of the general-knowledge sets: they were revised after
    observing earlier hosted outputs (cloze wording, one ambiguous strait
    question, aliases). Is the disclosure sufficient? Does the revision
    history undermine the pooled exploratory analysis or the ceiling finding?
Q7. Integrity of the screening-to-evaluation separation: five screening outputs
    were counted correct by manual inspection; two evaluation outputs were
    rescored after an alias fix. Are these handled consistently and
    transparently? Is the v1.0.1 rescoring legitimate, given that it was
    triggered by inspecting outputs?
Q8. Anything in the stated interpretation (S2.8, S8) that is unsupported,
    imprecise, or inconsistent with the raw files; anything missing from the
    limitations.

D. DELIVERABLE REQUESTED FROM THE REVIEWER
For each claim C1-C14: verdict (confirmed / confirmed with caveat / not
confirmed / wrong), with the section and item IDs you used.
Then: a list of concrete errors or discrepancies (severity, location, exact
quoted value, suggested correction), a list of methodological concerns ranked
by importance, and a short overall judgement of what the Nobel pilot does and
does not establish about the research question.
"""


# --------------------------------------------------------------------------
# S4: Nobel final item blocks
# --------------------------------------------------------------------------

def build_s4(nobel_q, by) -> str:
    for qid, item in nobel_q.items():
        nobel_template_parts(item)

    lines = [
        banner("S4. NOBEL FINAL RUN (DATASET v1.0.1), ITEM BY ITEM: 96 ITEMS x 4 CONDITIONS"),
        "\nAll 384 records of results/raw_outputs/nobel_qwen3_32b.jsonl (run nobel_qwen3_32b,\n"
        "2026-12-17T11:51:56Z to 11:55:49Z, raw file sha256 "
        + check_hash("results/raw_outputs/nobel_qwen3_32b.jsonl") + ").\n"
        "Dataset data/nobel_questions.json v1.0.1, sha256 "
        + check_hash("data/nobel_questions.json") + ".\n"
        "\nBlock format for each item (nl_001 to nl_096, dataset order):\n"
        "  ### id | domain | answer=<canonical answer JSON> | aliases=<alias list JSON>\n"
        "  Q: <direct question (condition A; also the stem of condition D)>\n"
        "     Condition B asks: Who was awarded the Nobel Prize in <category> in <year>?\n"
        "     Condition C asks: The Nobel Prize in <category> in <year> was awarded to ____.\n"
        "     (category and year are those shown in Q; verified for all 96 items)\n"
        "  A/B/C lines: <status> [<reason>] raw=<exact raw output as a JSON string literal>\n"
        "  D line: <status> [<reason>] raw=<exact raw output> | options=<exact shuffled option\n"
        "     list shown to the model> | correct=<letter>(<index>) | picked=<letter>(<index>)=<option\n"
        "     parsed from the output, or null>.\n"
        "  The D options list is [answer, *three distractors] shuffled; the three options other\n"
        "  than the canonical answer are the item's distractors (asserted: four distinct\n"
        "  options containing the answer). parse_method is explicit_letter for all 96 D outputs\n"
        "  (asserted) and is not repeated on each line.\n"
        "  Flags shown only when applicable: [CUT:finish_reason=length] output cut at max_tokens\n"
        "  (32 for A/B/C, 16 for D); [LENIENT] one of the six correct-scored outputs that also\n"
        "  name an unlisted second laureate (S5.1); [matched_aliases=<list>] and\n"
        "  [matched_distractors=<list>] are the evaluator's non-empty normalized match lists\n"
        "  (matched_aliases is omitted for exact_normalized_match, where it repeats the answer).\n"
        "Nothing in S4 is abbreviated: raw strings include every character, including trailing\n"
        "spaces and markdown markers. Item source pointers have the form \"Nobel Prize official\n"
        "laureates API, https://api.nobelprize.org/2.1/laureates (laureate id N, YEAR CATEGORY);\n"
        'accessed 2026-12-17".\n',
    ]
    for qid in sorted(nobel_q):
        item = nobel_q[qid]
        ev_d = by[qid]["D"]["evaluation"]
        opts = ev_d["option_order"]
        assert len(opts) == 4 and len(set(opts)) == 4
        assert item["answer"] in opts
        assert set(item["distractors"]) == set(opts) - {item["answer"]}
        lines.append(
            f"\n### {qid} | {item['domain']} | answer={j(item['answer'])} | aliases={j(item['aliases'])}\n"
            f"Q: {item['direct_question']}\n"
        )
        for cond in "ABCD":
            rec = by[qid][cond]
            ev = rec["evaluation"]
            meta = rec["generation"]["metadata"]
            flags = []
            if meta.get("finish_reason") == "length":
                flags.append("CUT:finish_reason=length")
            if (qid, cond) in LENIENT_SET:
                flags.append("LENIENT")
            if ev.get("matched_aliases") and ev.get("reason") != "exact_normalized_match":
                flags.append("matched_aliases=" + j(ev["matched_aliases"]))
            if ev.get("matched_distractors"):
                flags.append("matched_distractors=" + j(ev["matched_distractors"]))
            line = f"{cond} {ev['status']} [{ev['reason']}] raw={j(rec['raw_output'])}"
            if cond == "D":
                assert ev["option_order"] == rec["prompt"]["option_order"]
                assert ev["correct_option_letter"] == rec["prompt"]["correct_option_letter"]
                assert ev.get("parse_method") == "explicit_letter"
                line += (
                    f" | options={j(ev['option_order'])} | correct={ev['correct_option_letter']}({ev['correct_option_index']})"
                    f" | picked={ev.get('selected_letter')}({ev.get('selected_index')})={j(ev.get('selected_option'))}"
                )
            if flags:
                line += " [" + "] [".join(flags) + "]"
            lines.append(line + "\n")
    return "".join(lines)


# --------------------------------------------------------------------------
# S5: Nobel audits
# --------------------------------------------------------------------------

def build_s5(nobel_q, by) -> str:
    old_records = load_jsonl(DEV / "nobel_v1_0_0_archive/nobel_qwen3_32b.jsonl")
    old_by = {(r["question_id"], r["condition"]): r for r in old_records}
    assert len(old_records) == 384

    lines = [banner("S5. NOBEL AUDITS (RECOMPUTED FROM S4 RECORDS AND THE v1.0.0 ARCHIVE)")]

    # 5.0 compact audit tables
    a_fail = [qid for qid in sorted(nobel_q) if by[qid]["A"]["evaluation"]["status"] == "incorrect"]
    assert len(a_fail) == 42
    assert all(not by[qid]["A"]["evaluation"].get("matched_aliases") for qid in a_fail)
    distractor_named = [
        (qid, c) for qid in sorted(nobel_q) for c in "ABC"
        if by[qid][c]["evaluation"].get("matched_distractors")
    ]
    assert len(distractor_named) == 4
    d_fail = [qid for qid in sorted(nobel_q) if by[qid]["D"]["evaluation"]["status"] == "incorrect"]
    assert len(d_fail) == 17
    lines.append("\n5.0 Compact audit tables\n")
    lines.append("- Condition A strict-incorrect: 42 items; outputs containing any accepted alias: 0.\n")
    lines.append("- Free-form outputs (A/B/C) that name a listed distractor (hence cannot be correct):\n")
    lines.append("  " + ", ".join(f"{qid} {c}" for qid, c in distractor_named) + ".\n")
    lines.append("- Condition D strict-incorrect: 17 items. All parsed an explicit option letter\n")
    lines.append("  pointing to a listed distractor; the picked option equals the correct option in\n")
    lines.append("  0 of 17. (correct = correct letter(index); picked = letter(index)=selected_option)\n")
    for qid in d_fail:
        ev = by[qid]["D"]["evaluation"]
        item = nobel_q[qid]
        assert ev.get("parse_method") == "explicit_letter"
        assert ev.get("selected_option") in item["distractors"]
        assert ev.get("selected_index") != ev.get("correct_option_index")
        lines.append(
            f"  {qid} | answer={j(item['answer'])} | correct={ev['correct_option_letter']}({ev['correct_option_index']})"
            f" | picked={ev.get('selected_letter')}({ev.get('selected_index')})={j(ev.get('selected_option'))}"
            f" | picked_in_distractors=True\n"
        )
        assert ev.get("selected_option") != item["answer"]
    ad = [
        qid for qid in sorted(nobel_q)
        if by[qid]["A"]["evaluation"]["status"] == "correct" and by[qid]["D"]["evaluation"]["status"] == "incorrect"
    ]
    assert len(ad) == 10
    allinc = [
        qid for qid in sorted(nobel_q)
        if all(by[qid][c]["evaluation"]["status"] == "incorrect" for c in "ABCD")
    ]
    assert len(allinc) == 6
    lines.append("  (The same 17 D failures appear as D lines in S4, with raw outputs and options lists.)\n")
    lines.append("- Correct under A, incorrect under D: " + ", ".join(ad) + ".\n")
    lines.append("- Incorrect under all four conditions: " + ", ".join(allinc) + " (names in S2.3).\n")

    # 5.1 lenient
    lines.append(sub("5.1 Correct-scored free-form outputs that name a second, unlisted laureate (6 records)"))
    for qid, cond in LENIENT:
        rec = by[qid][cond]
        ev = rec["evaluation"]
        assert ev["status"] == "correct"
        lines.append(
            f"{qid} {cond} | answer={j(nobel_q[qid]['answer'])} | raw={j(rec['raw_output'])}"
            f" | reason={ev['reason']} | matched_aliases={j(ev.get('matched_aliases'))}"
            f" | matched_distractors={j(ev.get('matched_distractors'))}\n"
        )
    alt = {}
    for c in "ABCD":
        alt[c] = sum(1 for qid in nobel_q if by[qid][c]["evaluation"]["status"] == "correct") - sum(
            1 for qid, cc in LENIENT if cc == c
        )
    lines.append(
        f"If a human rater scored all six as not correct: A {alt['A']}/96, B {alt['B']}/96, "
        f"C {alt['C']}/96, D {alt['D']}/96 (A-D gap stays 26.0 pp).\n"
    )

    # 5.2 truncations
    trunc = [
        (qid, c) for qid in sorted(nobel_q) for c in "ABC"
        if by[qid][c]["generation"]["metadata"].get("finish_reason") == "length"
    ]
    assert len(trunc) == 14
    order = {c: i for i, c in enumerate("ABCD")}
    trunc.sort(key=lambda pair: (pair[0], order[pair[1]]))
    assert not any(
        by[qid]["D"]["generation"]["metadata"].get("finish_reason") == "length" for qid in nobel_q
    )
    ok_trunc = [t for t in trunc if by[t[0]][t[1]]["evaluation"]["status"] == "correct"]
    assert sorted(ok_trunc) == [("nl_034", "A"), ("nl_034", "B")]
    by_cond = Counter(c for _, c in trunc)
    lines.append(sub("5.2 Free-form outputs cut at the token limit (finish_reason=length): 14 records"))
    lines.append(
        f"By condition: A {by_cond['A']}, B {by_cond['B']}, C {by_cond['C']}; D had none (max_tokens 32 for A/B/C, 16 for D).\n"
        "12 scored incorrect, 2 scored correct (nl_034 A and B: the accepted alias appears before\n"
        "the cut in a sentence that identifies it as the winner).\n"
    )
    for qid, c in trunc:
        rec = by[qid][c]
        lines.append(
            f"{qid} {c} | status={rec['evaluation']['status']} | max_tokens={rec['max_tokens']}"
            f" | raw={j(rec['raw_output'])}\n"
        )

    # 5.3 diff
    diff = []
    for qid in sorted(nobel_q):
        for c in "ABCD":
            new = by[qid][c]
            old = old_by[(qid, c)]
            raw_changed = old["raw_output"] != new["raw_output"]
            status_changed = old["evaluation"]["status"] != new["evaluation"]["status"]
            if raw_changed or status_changed:
                diff.append((qid, c, old, new, raw_changed, status_changed))
    diff_keys = {(qid, c) for qid, c, _, _, _, _ in diff}
    expected_keys = {
        ("nl_012", "A"), ("nl_012", "B"), ("nl_012", "C"), ("nl_077", "C"),
        ("nl_009", "D"), ("nl_010", "D"), ("nl_056", "D"), ("nl_080", "D"),
        ("nl_081", "D"), ("nl_087", "D"), ("nl_089", "D"), ("nl_094", "D"),
    }
    assert diff_keys == expected_keys, sorted(diff_keys)
    lines.append(sub("5.3 Record-level difference between the superseded v1.0.0 run and the final v1.0.1 run"))
    lines.append(
        "12 of 384 records differ in raw output or status; the other 372 have identical raw\n"
        "outputs and identical statuses. Run v1.0.0: 11:44:54-11:49:56 UTC, dataset v1.0.0\n"
        "sha256 " + DATASET_V1_0_0_SHA + ", raw file sha256 "
        + check_hash("results/dev_screening/nobel_v1_0_0_archive/nobel_qwen3_32b.jsonl") + ".\n"
    )
    for qid, c, old, new, raw_changed, status_changed in diff:
        old_ev = old["evaluation"]
        new_ev = new["evaluation"]
        if c == "D":
            assert not status_changed and raw_changed
            assert old_ev.get("selected_letter") == new_ev.get("selected_letter")
            assert old_ev.get("selected_index") == new_ev.get("selected_index")
            lines.append(
                f"{qid} {c} | raw_changed=True | status {old_ev['status']} -> {new_ev['status']}"
                f" | picked={old_ev.get('selected_letter')}({old_ev.get('selected_index')}) in both runs\n"
                f"  old_raw={j(old['raw_output'])}\n  new_raw={j(new['raw_output'])}\n"
            )
        else:
            assert status_changed and not raw_changed
            lines.append(
                f"{qid} {c} | raw_changed=False | status {old_ev['status']} -> {new_ev['status']}\n"
                f"  raw={j(new['raw_output'])}\n"
            )

    # 5.4 aliases + hashes
    n012 = nobel_q["nl_012"]
    n077 = nobel_q["nl_077"]
    assert n012["aliases"] == ["Abiy A. Ali", "Abiy Ahmed", "Abiy Ali"] and n012["answer"] == "Abiy Ahmed Ali"
    assert n077["aliases"] == ["Hans Albrecht Bethe", "Hans A. Bethe"] and n077["answer"] == "Hans Bethe"
    lines.append(sub("5.4 Alias additions in v1.0.1 and dataset hashes"))
    lines.append(
        "nl_012 (Peace 2019, canonical \"Abiy Ahmed Ali\"): v1.0.0 aliases [] (as recorded in the\n"
        "pre-fix dataset audit); v1.0.1 aliases " + j(n012["aliases"]) + ".\n"
        "nl_077 (Physics 1967, canonical \"Hans Bethe\"): v1.0.0 aliases [\"Hans Albrecht Bethe\"];\n"
        "v1.0.1 aliases " + j(n077["aliases"]) + ".\n"
        "Dataset v1.0.0 sha256 " + DATASET_V1_0_0_SHA + "\n"
        "Dataset v1.0.1 sha256 " + check_hash("data/nobel_questions.json") + "\n"
    )

    # 5.5 archive caveat
    hashes_txt = (DEV / "nobel_v1_0_0_archive/hashes.txt").read_text(encoding="utf-8").rstrip("\n")
    lines.append(sub("5.5 Archived hashes.txt snapshot and hash caveat"))
    lines.append("Archive hashes.txt, reproduced verbatim (written at 12:51 UTC, before the rerun):\n")
    lines.append(hashes_txt + "\n")
    lines.append(
        "Caveat: the second path line of hashes.txt records the state of\n"
        "results/raw_outputs/nobel_qwen3_32b.jsonl at archive time, before it was replaced by\n"
        "the v1.0.1 rerun. After the rerun, the final file has hash\n"
        + check_hash("results/raw_outputs/nobel_qwen3_32b.jsonl") + ",\n"
        "while the archived v1.0.0 copy retains hash\n"
        + check_hash("results/dev_screening/nobel_v1_0_0_archive/nobel_qwen3_32b.jsonl")
        + " (matching the archive line).\n"
    )

    # 5.6 verdict
    lines.append(sub("5.6 Verdict of the manual audit of failure outputs"))
    lines.append(
        "- All 42 condition-A strict-incorrect outputs were inspected against the expected\n"
        "  laureate and aliases; none contains the correct laureate in any name form. They are\n"
        '  wrong laureates, wrong-year associations, multi-name guesses, or false "not awarded"\n'
        '  statements. One (nl_021 A) is a 32-token truncation mid-sentence: "Rosalind Franklin\n'
        '  did not win the Nobel Prize in Physiology or Medicine in 1914. The 1914 prize was\n'
        '  awarded to Robert" (cut before "Barany"); its B output is also incorrect, its C and\n'
        "  D outputs are correct.\n"
        "- All 17 condition-D strict-incorrect outputs were parsed from explicit option letters\n"
        "  that point to a listed distractor; none is an option-parsing artifact. Two are\n"
        "  letter-only (nl_081 D \"C.\", nl_087 D \"A.\").\n"
        "- Six correct-scored free-form outputs name the accepted alias alongside an unlisted\n"
        "  second laureate (5.1); the frozen evaluator accepts them because the accepted alias\n"
        "  is present with no listed distractor and no local negation.\n"
        "- Fourteen free-form outputs hit the 32-token limit (4 A, 8 B, 2 C); 12 scored\n"
        "  incorrect and 2 scored correct (nl_034 A and B, where the accepted alias appears\n"
        "  before the cut in a sentence that identifies it as the winner).\n"
    )
    return "".join(lines)


# --------------------------------------------------------------------------
# S6: screening
# --------------------------------------------------------------------------

def simple_norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower().replace(".", " ").replace("-", " ")
    return " ".join(text.split())


def build_s6(nobel_q) -> str:
    nobel_rows = load_jsonl(DEV / "nobel_screen.jsonl")
    county_rows = load_jsonl(DEV / "county_screen.jsonl")
    assert len(nobel_rows) == 48 and len(county_rows) == 40
    nobel_strict = Counter(r["status"] for r in nobel_rows)
    county_strict = Counter(r["status"] for r in county_rows)
    assert dict(nobel_strict) == {"correct": 18, "incorrect": 30}
    assert dict(county_strict) == {"correct": 2, "incorrect": 38}
    strict_correct_nobel = {r["id"] for r in nobel_rows if r["status"] == "correct"}
    counted_correct = strict_correct_nobel | set(NOBEL_SCREEN_MANUAL_CORRECT)
    for mid in NOBEL_SCREEN_MANUAL_CORRECT:
        assert mid not in strict_correct_nobel
    assert len(counted_correct) == 23

    lines = [banner("S6. DIRECT-ONLY SCREENING AND SCREENING-TO-EVALUATION EXCLUSION")]
    lines.append(
        "\n6.1 Method\n"
        "Each candidate question was sent once to the hosted model with the condition-A\n"
        'system prompt ("Answer the question with a short, direct answer. Do not explain."),\n'
        "no answer options, max_tokens=32, temperature=0.0, top_p=1.0, seed=20261217,\n"
        "chat_template_kwargs.enable_thinking=false. Status was assigned by the same\n"
        "deterministic alias-containment evaluator, with accept lists limited to the forms\n"
        "in the candidate file. For the Nobel pool, five outputs that named the correct\n"
        "laureate in a different name form were counted correct after manual inspection\n"
        "(marked below); county-seat outputs were inspected and needed no correction.\n"
        "\n6.2 Summary\n"
        "US county seats: 40 screened, 2 correct, 38 incorrect (95.0% failure). Rejected:\n"
        "near-total failure points to absent knowledge, not formulation-sensitive expression.\n"
        "  Strict correct ids: cs_001 (Greeley County, Kansas -> Tribune), cs_021 (Cimarron\n"
        "  County, Oklahoma -> Boise City). The pool was not scaled further.\n"
        "Nobel laureates (year x category): 48 screened. Strict script: 18/48 correct.\n"
        "After the five manual name-form corrections: 23/48 = 47.9% counted correct, 25/48\n"
        "= 52.1% failed (accepted domain). Failures by category (failed/screened):\n"
        "  Physics 4/8, Chemistry 3/8, Physiology or Medicine 5/8, Literature 1/8,\n"
        "  Peace 7/8, Economic Sciences 5/8.\n"
        "Manual corrections (counted correct after inspection):\n"
    )
    for mid in sorted(NOBEL_SCREEN_MANUAL_CORRECT):
        row = next(r for r in nobel_rows if r["id"] == mid)
        lines.append(
            f"  {mid} | {row['meta']['category']} {row['meta']['year']} | expected={j(row['answer'])}"
            f" | raw={j(row['raw_output'])} | {NOBEL_SCREEN_MANUAL_CORRECT[mid]}\n"
        )
    lines.append(
        "All 48 screened items were discarded; the evaluation set excludes every screened\n"
        "year-category pair and every screened laureate (recomputed exclusion check in 6.5).\n"
    )

    lines.append(sub("6.3 Nobel screening rows (48). Format: id | category year | expected | raw | strict"))
    lines.append("In both screening files the accept list equals [expected answer] for every row (asserted);\n")
    lines.append("it is therefore not repeated per row.\n")
    for row in nobel_rows:
        m = row["meta"]
        assert row["question"] == f"Who won the Nobel Prize in {m['category']} in {m['year']}?", row["id"]
        assert row["accept"] == [row["answer"]]
        flags = []
        if row["finish_reason"] == "length":
            flags.append("CUT:finish_reason=length")
        if row.get("matched_alias"):
            flags.append("matched_alias=" + str(row["matched_alias"]))
        counted = row["id"] in counted_correct
        tail = (" [" + "] [".join(flags) + "]") if flags else ""
        lines.append(
            f"{row['id']} | {m['category']} {m['year']} | expected={j(row['answer'])}"
            f" | raw={j(row['raw_output'])}"
            f" | strict={row['status']} | counted_correct={'yes' if counted else 'no'}{tail}\n"
        )

    lines.append(sub("6.4 US county-seat screening rows (40; rejected domain)"))
    for row in county_rows:
        assert row["accept"] == [row["answer"]]
        flags = []
        if row["finish_reason"] == "length":
            flags.append("CUT:finish_reason=length")
        if row.get("matched_alias"):
            flags.append("matched_alias=" + str(row["matched_alias"]))
        tail = (" [" + "] [".join(flags) + "]") if flags else ""
        lines.append(
            f"{row['id']} | Q: {row['question']} | expected={j(row['answer'])}"
            f" | raw={j(row['raw_output'])}"
            f" | strict={row['status']}{tail}\n"
        )

    # exclusion check
    screened_pairs = {(r["meta"]["year"], r["meta"]["category"]) for r in nobel_rows}
    eval_pairs = set()
    for q in nobel_q.values():
        match = re.search(r", (\d{4}) ([^)]+)\)", q["source"])
        assert match, q["id"]
        eval_pairs.add((int(match.group(1)), match.group(2)))
    screened_names = {simple_norm(r["answer"]) for r in nobel_rows}
    eval_names = {simple_norm(q["answer"]) for q in nobel_q.values()}
    eval_alias_names = {simple_norm(a) for q in nobel_q.values() for a in q["aliases"]}
    assert not (screened_pairs & eval_pairs)
    assert not (screened_names & eval_names)
    assert not (screened_names & eval_alias_names)
    lines.append(sub("6.5 Screening-to-evaluation exclusion check (recomputed from S6 rows and S4 items)"))
    lines.append(
        f"screened year-category pairs: {len(screened_pairs)}; evaluation year-category pairs: {len(eval_pairs)}; "
        f"overlap: {len(screened_pairs & eval_pairs)}\n"
        f"overlap of screened canonical names with evaluation canonical names: {len(screened_names & eval_names)}\n"
        f"overlap of screened canonical names with evaluation aliases: {len(screened_names & eval_alias_names)}\n"
    )
    return "".join(lines)


# --------------------------------------------------------------------------
# S7: general-knowledge hosted runs
# --------------------------------------------------------------------------

def general_accuracy_table(summary_name: str, label: str) -> str:
    summary = load_json(METRICS / f"{summary_name}_summary.json")
    run_name = summary_name
    records = load_jsonl(RAW / f"{run_name}.jsonl")
    lines = []
    for c in "ABCD":
        o = summary["overall"][c]
        statuses = Counter(r["evaluation"]["status"] for r in records if r["condition"] == c)
        assert statuses.get("correct", 0) == o["correct"] and statuses.get("incorrect", 0) == o["incorrect"]
        assert statuses.get("needs_review", 0) == 0 and o["needs_review"] == 0
        lines.append(
            f"  {label:<22s} {c} | {o['correct']:>3d}/{o['n']:<3d} | {f1(o['accuracy_pct']):>5s}% "
            f"({f1(o['accuracy_ci_low_pct'])}-{f1(o['accuracy_ci_high_pct'])})\n"
        )
    return "".join(lines)


def paired_lines(summary_name: str) -> str:
    summary = load_json(METRICS / f"{summary_name}_summary.json")
    pc = summary["paired_comparisons"]["comparisons"]
    records = load_jsonl(RAW / f"{summary_name}.jsonl")
    by_item = defaultdict(dict)
    for r in records:
        by_item[r["question_id"]][r["condition"]] = r
    lines = []
    lines.append("  Comparison  Difference (pp)  Bootstrap 95% CI       Discordant  Exact p    Holm p\n")
    for key in COMPARE_ORDER:
        e = pc[key]
        first, second = key.split("_vs_")
        n10 = sum(1 for q in by_item if by_item[q][first]["evaluation"]["status"] == "correct" and by_item[q][second]["evaluation"]["status"] != "correct")
        n01 = sum(1 for q in by_item if by_item[q][first]["evaluation"]["status"] != "correct" and by_item[q][second]["evaluation"]["status"] == "correct")
        assert n10 == e["n10_first_correct_second_incorrect"]
        assert n01 == e["n01_first_incorrect_second_correct"]
        diff_txt = fs(e["accuracy_difference_first_minus_second"])
        ci_txt = f"[{fs(e['difference_ci_low'])}, {fs(e['difference_ci_high'])}]"
        p_txt = fp(e["mcnemar_exact_p"])
        lines.append(
            f"  {first} vs {second}    {diff_txt:>7s}         {ci_txt:<22s}        "
            f"{n10:>2d} / {n01:<2d}    {p_txt:<9s}  {fp(e['p_adjusted_holm'])}\n"
        )
    return "".join(lines)


def build_s7() -> str:
    lines = [banner("S7. GENERAL-KNOWLEDGE HOSTED RUNS (ORIGINAL, CHALLENGE, HARD; POOLED EXPLORATORY)")]

    lines.append("\n7.1 Runs and accuracy (95% Wilson CIs; needs_review = 0 everywhere)\n")
    run_specs = (
        ("pilot_qwen3_32b", "data/questions.json", "Original (n=60)"),
        ("challenge_qwen3_32b", "data/challenge_questions.json", "Challenge (n=60)"),
        ("hard_qwen3_32b", "data/hard_questions.json", "Hard (n=80)"),
        ("pooled_200_qwen3_32b", None, "Pooled (n=200)"),
    )
    for run, dspath, label in run_specs:
        if dspath:
            m = load_json(RAW / f"{run}_manifest.json")
            assert m["status"] == "completed"
            lines.append(
                f"{run}: {m['started_utc']} to {m['finished_utc']} UTC, {m['n_records_written']} records, "
                f"dataset {dspath} v{m['dataset']['version']}, sha256 {m['dataset']['sha256']}, raw sha256 "
                f"{check_hash('results/raw_outputs/' + run + '.jsonl')}\n"
            )
        else:
            lines.append(
                "pooled_200_qwen3_32b: 800 records, byte concatenation of the three raw files above "
                f"(no manifest), raw sha256 {sha256_file(RAW / 'pooled_200_qwen3_32b.jsonl')}\n"
            )
        lines.append(general_accuracy_table(run, label))

    pooled = load_json(METRICS / "pooled_200_qwen3_32b_summary.json")
    lines.append("\n7.2 Consistency and recovery (pooled n=200)\n")
    patterns = ", ".join(f"{p['pattern']} {p['count']}" for p in pooled["consistency"]["patterns"])
    c = pooled["consistency"]
    lines.append(
        f"Patterns (A,B,C,D): {patterns}. All-correct CCCC {c['all_correct']} ({f1(c['all_correct_pct'])}%), "
        f"mixed {c['mixed_outcome_count']} ({f1(c['mixed_outcome_pct'])}%), all-incorrect IIII "
        f"{c['all_strict_incorrect']}.\n"
    )
    rec = pooled["recovery"]
    fail_ids = rec["direct_strict_incorrect_ids"]
    assert len(fail_ids) == 4
    lines.append(f"Direct-QA failures: {len(fail_ids)} ({', '.join(fail_ids)}). Recovery (95% Wilson CI):\n")
    rec_ids = {
        "B": ["cgeo_09", "hgeo_10"],
        "C": ["cgeo_09", "cgeo_13", "hgeo_10"],
        "D": list(fail_ids),
    }
    for cond, label in (("B", "Paraphrase"), ("C", "Cloze"), ("D", "Multiple choice")):
        e = rec["by_alternative"][cond]
        assert e["question_ids"] == rec_ids[cond]
        lines.append(
            f"  {cond} {label:<16s} {e['numerator']}/{e['denominator']} = {f1(e['rate_pct'])}% "
            f"({f1(e['ci_low'] * 100)}-{f1(e['ci_high'] * 100)})  ids: {', '.join(e['question_ids'])}\n"
        )
    any_e = rec["any_alternative"]
    lines.append(
        f"  Any of B/C/D     {any_e['numerator']}/{any_e['denominator']} = {f1(any_e['rate_pct'])}% "
        f"({f1(any_e['ci_low'] * 100)}-{f1(any_e['ci_high'] * 100)})  ids: {', '.join(fail_ids)}\n"
        f"  None             {rec['not_recovered']['numerator']}/{rec['not_recovered']['denominator']}\n"
    )
    for run, label in (("pilot_qwen3_32b", "Original"), ("challenge_qwen3_32b", "Challenge"), ("hard_qwen3_32b", "Hard")):
        s = load_json(METRICS / f"{run}_summary.json")["recovery"]
        ids = s["direct_strict_incorrect_ids"]
        if not ids:
            lines.append(f"Per set: {label} 0 direct failures (recovery undefined, 0/0).\n")
        else:
            parts = ", ".join(
                f"{cond} {s['by_alternative'][cond]['numerator']}/{s['by_alternative'][cond]['denominator']}"
                for cond in "BCD"
            )
            lines.append(
                f"Per set: {label} {len(ids)} direct failures ({', '.join(ids)}); {parts}; "
                f"any {s['any_alternative']['numerator']}/{s['any_alternative']['denominator']}.\n"
            )

    lines.append("\n7.3 Paired comparisons (pooled n=200; same methods as S2.5)\n")
    lines.append(paired_lines("pooled_200_qwen3_32b"))
    lines.append("Per-set comparisons: all Holm-adjusted p = 1.000 (no significant difference in any set).\n")

    lines.append("\n7.4 Per-domain pooled accuracy (correct out of 50 items per domain per condition)\n")
    pd = pooled["per_domain"]
    lines.append("  Domain              A   B   C   D\n")
    for domain in ("geography", "science", "history", "general_knowledge"):
        row = {cond: pd[domain][cond]["correct"] for cond in "ABCD"}
        lines.append(f"  {domain:<18s} {row['A']:>3d} {row['B']:>3d} {row['C']:>3d} {row['D']:>3d}\n")
    lines.append("All four direct failures were geography items.\n")

    lines.append(sub("7.5 All 20 non-correct outputs in the three general-knowledge hosted runs"))
    lines.append("Every general-knowledge record not listed here scored strict correct (zero needs_review),\n")
    lines.append("so the accuracy, consistency, recovery, and paired tables above follow from this list\n")
    lines.append("(an item appears once for each non-correct condition, e.g. hgeo_18 for A, B, C).\n")
    general_specs = (
        ("pilot_qwen3_32b", "data/questions.json", "results/raw_outputs/pilot_qwen3_32b.jsonl"),
        ("challenge_qwen3_32b", "data/challenge_questions.json", "results/raw_outputs/challenge_qwen3_32b.jsonl"),
        ("hard_qwen3_32b", "data/hard_questions.json", "results/raw_outputs/hard_qwen3_32b.jsonl"),
    )
    total_bad = 0
    for run_name, dspath, rawpath in general_specs:
        ds = {q["id"]: q for q in load_json(ROOT / dspath)["questions"]}
        records = load_jsonl(ROOT / rawpath)
        bad = [r for r in records if r["evaluation"]["status"] != "correct"]
        total_bad += len(bad)
        lines.append(f"\n-- {run_name}: {len(bad)} non-correct of {len(records)}\n")
        for rec in bad:
            q = ds[rec["question_id"]]
            ev = rec["evaluation"]
            extra = ""
            if rec["condition"] == "D":
                extra = (
                    f" | options={j(ev.get('option_order'))} | correct={ev.get('correct_option_letter')}({ev.get('correct_option_index')})"
                    f" | picked={ev.get('selected_letter')}({ev.get('selected_index')})={j(ev.get('selected_option'))}"
                    f" | parse={ev.get('parse_method')}"
                )
            flags = []
            if rec["generation"]["metadata"].get("finish_reason") == "length":
                flags.append("CUT:finish_reason=length")
            tail = (" [" + "] [".join(flags) + "]") if flags else ""
            lines.append(
                f"{rec['question_id']} {rec['condition']} | Q: {q['direct_question']} | expected={j(q['answer'])}"
                f" | raw={j(rec['raw_output'])} | status={ev['status']} | reason={ev['reason']}"
                f" | matched_distractors={j(ev.get('matched_distractors'))}"
                f" | finish_reason={rec['generation']['metadata'].get('finish_reason')}{extra}{tail}\n"
            )
    assert total_bad == 20
    lines.append(f"Total non-correct general-set outputs: {total_bad} (all genuine wrong answers).\n")
    lines.append(
        "Judgement notes: hgeo_10 A \"The strait between Ellesmere Island and Greenland is the\n"
        "Smith Sound.\" is scored incorrect because Smith Sound is a segment of Nares Strait,\n"
        "not the strait's name; a stricter reading as partially correct would leave 3 pooled\n"
        "direct failures with any-alternative recovery 3/3 (B 1/3, C 2/3, D 3/3) and no change\n"
        "in interpretation. hgeo_18 (largest continuous sand desert) outputs \"The Sahara\n"
        "Desert.\" under A and B and \"Sahara Desert\" under C; the canonical answer is\n"
        "Rub' al Khali (the Sahara is larger but not a continuous sand body), so these are\n"
        "scored incorrect after the wording revision. In every non-correct output, no alias\n"
        "of the expected answer appears.\n"
    )
    return "".join(lines)


# --------------------------------------------------------------------------
# S8: limitations
# --------------------------------------------------------------------------

def build_s8() -> str:
    return banner("S8. LIMITATIONS, DISCLOSURES, ENVIRONMENT") + """
1. No independent human audit of any dataset, alias, distractor, or output score.
   General sets are author-curated; Nobel items are API-derived. The audit in S5
   is the authors' own inspection, and the audit in S1.7 is a programmatic check
   against the cached API record.
2. One model (operator-reported Qwen/Qwen3-32B fp8 via vLLM) and one frozen
   decoding configuration. Model identity is operator-reported, not verified.
3. Condition D exposes four same-category candidates, so its 35/42 recovery
   cannot be attributed to recall or internal knowledge. No controls hold option
   exposure constant; no confidence elicitation; no option reordering.
4. One paraphrase and one cloze per fact; no within-fact surface variation.
   Free-form recovery rates (5/42, 8/42) rest on small counts with wide CIs.
5. Lenient scoring for alias-plus-unlisted-name outputs (six records) and
   32-token truncation (14 records, 2 scored correct). Strict-reading
   sensitivity is reported (A 53, B 51, C 48, D 79 of 96).
6. Greedy decoding on a shared vLLM server is not bitwise reproducible across
   runs: 8 D outputs differed only in verbosity between v1.0.0 and v1.0.1, with
   unchanged choices and statuses; A/B/C outputs were identical.
7. Post-run revision: the Nobel dataset changed from v1.0.0 to v1.0.1 after
   inspecting run outputs; the v1.0.0 run and derived audits are archived and
   labeled SUPERSEDED. The archived hashes.txt snapshot is explained in S5.5.
8. Screening used the same model and a direct prompt; the evaluation set's A
   failure rate (43.8%) is lower than the screening failure rate (52.1%). The
   county-seat domain (95% failure) was rejected and not scaled.
9. Small per-category cells (16 items); no claim about any single category.
10. The endpoint base URL is an ephemeral Cloudflare quick tunnel; rerunning the
    hosted commands requires a current URL in config.yaml.
11. Historical local runs (Qwen2.5-0.5B CPU; smoke test) used an earlier
    evaluator/dataset revision, are not comparable results, and are omitted.
12. Environment: client Python 3.11.4 on Windows 10 (10.0.19045-SP0, AMD64,
    8 CPUs) with numpy 1.26.4, scipy 1.15.3, pandas 2.3.1, matplotlib 3.9.2,
    PyYAML 6.0.3, pytest 8.3.5, torch 2.6.0+cpu, transformers 4.57.3; CUDA not
    available locally. All hosted inference ran on the remote server; the local
    machine only ran the client, analysis, figures, and tests.
13. Selection effect: the Nobel set is a difficulty-enriched evaluation, not a
    representative sample. The domain was chosen because the direct-only screen
    failed on 25/48 = 52.1% of candidates; the 43.8% direct-failure rate (42/96)
    and the recovery rates (same 42-item denominator) are conditional on that
    choice and are not an estimate of the model's general failure rate.
14. Jointly awarded prizes: the offline audit (S1.7) found exactly one API
    laureate entry for each of the 96 year-category pairs (counting persons and
    organisations), so 0 items are shared prizes; 0 checks failed. This is
    programmatic against the cached official API record, not human review.
15. Not done, because each needs new model runs, a second annotator, or both:
    independent blind adjudication of the evaluator and item pool; condition-D
    controls (option reorder, confidence, candidates-without-constraint control,
    option generation); a second model on the frozen 96 items; a representative
    or prespecified fresh item set. The five open methodological items and
    their disposition are recorded in S1.7.
"""


# --------------------------------------------------------------------------
# S9: statistics reproduction appendix
# --------------------------------------------------------------------------

def extract_function_source(py_path: Path, func_name: str) -> str:
    import ast

    source = py_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            segment = ast.get_source_segment(source, node)
            assert segment is not None
            return segment
    raise KeyError(func_name)


S9_FUNCTIONS = (
    "wilson_interval",
    "build_status_matrix",
    "_strict_binary",
    "mcnemar_exact",
    "_paired_counts",
    "paired_comparison",
    "holm_adjust",
    "paired_comparisons",
)

S9_HEADER = '''"""Standalone recomputation of the Nobel accuracy and paired-comparison tables.

The eight functions below are copied verbatim from src/analysis.py. Run from the
repository root with numpy and scipy installed; no model calls, no network.
"""

import itertools
import json
import math
from collections import defaultdict
from statistics import NormalDist
from typing import Any, Sequence

import numpy as np

STATUS_CODE = {"correct": "C", "incorrect": "I", "needs_review": "R"}
CONDITION_ORDER = ("A", "B", "C", "D")


'''

S9_TAIL = '''

with open("results/raw_outputs/nobel_qwen3_32b.jsonl", encoding="utf-8") as handle:
    records = [json.loads(line) for line in handle if line.strip()]

for cond in "ABCD":
    statuses = [r["evaluation"]["status"] for r in records if r["condition"] == cond]
    n = len(statuses)
    c = statuses.count("correct")
    lo, hi = wilson_interval(c, n)
    print(cond, f"{c}/{n}", f"{100 * c / n:.1f}%",
          f"[{100 * lo:.1f}, {100 * hi:.1f}]")

paired = paired_comparisons(records)
for key, value in paired["comparisons"].items():
    print(
        key,
        f"diff {100 * value['accuracy_difference_first_minus_second']:+.1f} pp",
        f"CI [{100 * value['difference_ci_low']:+.1f}, {100 * value['difference_ci_high']:+.1f}]",
        f"discordant {value['n10_first_correct_second_incorrect']}/{value['n01_first_incorrect_second_correct']}",
        f"exact p {value['mcnemar_exact_p']:.6g}",
        f"holm p {value['p_adjusted_holm']:.6g}",
    )
'''


def build_s9() -> str:
    analysis = ROOT / "src/analysis.py"
    blocks = []
    for name in S9_FUNCTIONS:
        body = extract_function_source(analysis, name)
        assert body.startswith(f"def {name}("), (name, body[:40])
        blocks.append(f"# ==== src/analysis.py :: {name} (verbatim) ====\n{body}\n")
    script = S9_HEADER + "\n\n".join(blocks).rstrip("\n") + "\n" + S9_TAIL
    return (
        banner("S9. STATISTICS REPRODUCTION APPENDIX")
        + "Source file: src/analysis.py, sha256 " + sha256_file(analysis) + ".\n"
        "The eight functions in 9.1 are extracted verbatim from src/analysis.py (no\n"
        "edits) so that the Wilson intervals, status matrix, exact McNemar test, paired\n"
        "percentile bootstrap, and Holm adjustment can be inspected without the full\n"
        "source bundle. Section 9.2 is a complete standalone script: it adds the imports,\n"
        "the two module constants used by those functions, and a driver that recomputes\n"
        "the four Nobel accuracy rows and the six paired-comparison rows from the\n"
        "raw-output file.\n\n"
        "9.1 Functions extracted verbatim from src/analysis.py\n"
        + "\n".join(blocks)
        + "\n9.2 Standalone script (extracted functions plus driver)\n"
        "Save the text between the BEGIN and END markers as stats_check.py in the\n"
        "repository root and run: .venv/Scripts/python.exe stats_check.py\n"
        "No model calls and no network access; numpy and scipy are required.\n\n"
        "----- BEGIN stats_check.py -----\n"
        + script
        + "----- END stats_check.py -----\n"
        "\nExpected output: the four accuracy rows match S2.1 (A 54/96 56.2%, B 54/96\n"
        "56.2%, C 50/96 52.1%, D 79/96 82.3%) and the six paired rows match S2.5\n"
        "(differences, bootstrap CIs, discordant counts, exact p, Holm p). The bootstrap\n"
        "uses numpy.random.default_rng(20261217) and 10,000 resamples of questions, so a\n"
        "rerun with the same numpy version reproduces the CIs to the printed precision.\n"
        "\nEND OF REVIEW PACKET\n"
    )


def main() -> None:
    nobel_q, nobel_records, by = load_nobel()
    # status counts sanity for the final Nobel run
    counts = {c: Counter(by[qid][c]["evaluation"]["status"] for qid in nobel_q) for c in "ABCD"}
    assert counts["A"]["correct"] == 54 and counts["A"]["incorrect"] == 42
    assert counts["B"]["correct"] == 54 and counts["B"]["incorrect"] == 42
    assert counts["C"]["correct"] == 50 and counts["C"]["incorrect"] == 46
    assert counts["D"]["correct"] == 79 and counts["D"]["incorrect"] == 17
    assert all(counts[c].get("needs_review", 0) == 0 for c in "ABCD")

    text = "".join(
        [
            build_header(),
            build_s1(nobel_q),
            build_s2(nobel_q, nobel_records, by),
            build_s3(),
            build_s4(nobel_q, by),
            build_s5(nobel_q, by),
            build_s6(nobel_q),
            build_s7(),
            build_s8(),
            build_s9(),
        ]
    )
    if not text.endswith("\n"):
        text += "\n"
    OUT.write_text(text, encoding="utf-8", newline="\n")
    data = text.encode("utf-8")
    print(f"wrote {OUT.name}: {len(data)} bytes, {text.count(chr(10))} lines")


if __name__ == "__main__":
    main()
