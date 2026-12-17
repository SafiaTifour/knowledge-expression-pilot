# Results directory

Only raw model outputs are scientific data. Metrics, CSV tables, and figures
under each run are deterministic derivatives of JSONL records and can be
regenerated with `experiments/analyze_results.py`.

## Layout

```text
results/
├── raw_outputs/
│   ├── pilot_qwen3_32b.jsonl / _manifest.json          # original 60-item hosted run
│   ├── challenge_qwen3_32b.jsonl / _manifest.json      # challenge 60-item hosted run
│   ├── hard_qwen3_32b.jsonl / _manifest.json           # hard 80-item hosted run
│   ├── nobel_qwen3_32b.jsonl / _manifest.json          # Nobel 96-item niche hosted run (dataset v1.0.1)
│   └── pooled_200_qwen3_32b.jsonl                      # byte concatenation of the three (no manifest)
├── metrics/
│   ├── {pilot,challenge,hard,nobel}_qwen3_32b_summary.json
│   ├── {pilot,challenge,hard,nobel}_qwen3_32b_per_item.csv
│   ├── pooled_200_qwen3_32b_summary.json
│   └── pooled_200_qwen3_32b_per_item.csv
├── figures/
│   ├── {pilot,challenge,hard,nobel}_qwen3_32b_{accuracy_by_condition,accuracy_by_domain,response_patterns,recovery}.png
│   └── pooled_200_qwen3_32b_{...}.png
├── primary_run.log                                     # console transcript, original run
├── challenge_run.log                                   # console transcript, challenge run
├── hard_run.log                                        # console transcript, hard run
├── nobel_run.log                                       # console transcript, Nobel run
└── dev_screening/                                      # Nobel candidate pool, direct-only screening outputs, audits
    └── nobel_dataset_validity_audit.txt                # offline validity audit of the 96 Nobel items (0 failed checks)
```

## Hosted runs (primary)

All four hosted runs use the OpenAI-compatible endpoint (`agent-model`,
operator-reported `Qwen/Qwen3-32B` fp8) with greedy decoding, seed 20261217,
thinking disabled, sequential requests, and the deterministic evaluator described
in the repository README. Each completed with the expected record count and
manifest status `completed`; every non-correct output was hand-audited (see
`REPORT.md`).

| Run | Dataset | Version | SHA-256 | Records | Strict accuracy A/B/C/D (correct/n) |
| --- | --- | --- | --- | --- | --- |
| `pilot_qwen3_32b` | `data/questions.json` | 1.2.0 | `f690c32fa9da975fd15d7121d95f3a7a6fb9756492ecc914a1a8a0ab208b557e` | 240 | 60/60, 60/60, 60/60, 59/60 |
| `challenge_qwen3_32b` | `data/challenge_questions.json` | 1.1.0 | `6d3a4229ca7c866151221733912f3ee51eadf7f82bed0b7ceefe815e1f137aa4` | 240 | 58/60, 57/60, 60/60, 60/60 |
| `hard_qwen3_32b` | `data/hard_questions.json` | 1.2.0 | `855aa7045adca86e2c400a83bb5d8888bfad93b517205c547640cb2a2b434e80` | 320 | 78/80, 77/80, 74/80, 77/80 |
| `nobel_qwen3_32b` | `data/nobel_questions.json` | 1.0.1 | `4185930504ae242a9beed43f9cce8185820c1d5421057024448791b556c959f9` | 384 | 54/96, 54/96, 50/96, 79/96 |
| `pooled_200_qwen3_32b` | concatenation | — | — | 800 (200 questions) | 196/200, 194/200, 194/200, 196/200 |

There were zero `needs_review` outputs across all 1,184 hosted records. The
pooled row is an exploratory secondary analysis; it has no manifest because it is
built by concatenating the three verified raw-output files. Per-set summaries and
paired comparisons are the primary outputs. The Nobel run is a separate
niche-domain pilot on a fresh 96-item set, not part of the pooled 200-item
analysis.

To rebuild pooled outputs:

```bash
.venv/Scripts/python.exe -c "from pathlib import Path; Path('results/raw_outputs/pooled_200_qwen3_32b.jsonl').write_bytes(b''.join(Path(f'results/raw_outputs/{n}.jsonl').read_bytes() for n in ['pilot_qwen3_32b','challenge_qwen3_32b','hard_qwen3_32b']))"
.venv/Scripts/python.exe experiments/analyze_results.py --run-name pooled_200_qwen3_32b
```

## Record schema (JSONL, one JSON object per line)

Top-level keys: `run_name`, `timestamp_utc`, `question_id`, `domain`,
`condition` (`A`/`B`/`C`/`D`), `condition_name`, `prompt` (exact messages sent),
`max_tokens`, `generation` (model id, decoding settings, latency, host-side
metadata such as request id/usage when available), `raw_output` (verbatim
decoded text), and `evaluation` (status, parsed answer, normalized candidate,
matched aliases/distractors, reason, and MC option metadata for condition D).

## Recomputing metrics

From the repository root, with no model calls:

```bash
.venv/Scripts/python.exe experiments/analyze_results.py --run-name pilot_qwen3_32b
.venv/Scripts/python.exe experiments/analyze_results.py --run-name challenge_qwen3_32b
.venv/Scripts/python.exe experiments/analyze_results.py --run-name hard_qwen3_32b
.venv/Scripts/python.exe experiments/analyze_results.py --run-name nobel_qwen3_32b
```

To recompute free-form evaluations from stored raw outputs with the current
evaluator, add `--rescore` (and `--dataset` for non-default datasets).

## Provenance

Do not hand-edit raw JSONL outputs. If a record needs re-scoring after an
evaluator change, rerun `analyze_results.py` on the unchanged raw outputs and
record the change. Manifests store the dataset version and SHA-256 and the
redacted configuration; API keys are never written anywhere under `results/`.
