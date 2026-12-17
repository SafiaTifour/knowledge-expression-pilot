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
├── dev_screening/                                      # niche candidate pools, direct-only screening outputs, audits, works
│   ├── nobel_dataset_validity_audit.txt                # offline validity audit of the 96 Nobel items (0 failed checks)
│   └── nobel_v1_0_0_archive/                           # archived first Nobel run (dataset v1.0.0)
├── primary_run.log                                     # console transcript, original run
├── challenge_run.log                                   # console transcript, challenge run
├── hard_run.log                                        # console transcript, hard run
├── nobel_run.log                                       # console transcript, Nobel run
├── smoke_test/                                         # 2-question pipeline check, local model
└── fallback_local_qwen2_5_0_5b/                        # historical 60-item local-model validation run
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
| `pilot_qwen3_32b` | `data/questions.json` | 1.2.0 | `52db0e1f12da37a8acb479e03a99f2b3677880e2b2ece35a221dfbfe1a1f81e5` | 240 | 60/60, 60/60, 60/60, 59/60 |
| `challenge_qwen3_32b` | `data/challenge_questions.json` | 1.1.0 | `4eba8a6a980fb38815428bbbd1dd5ca313870b4d190040d748ff20c24791b901` | 240 | 58/60, 57/60, 60/60, 60/60 |
| `hard_qwen3_32b` | `data/hard_questions.json` | 1.2.0 | `840c99e5ccdf095b730f351f0cab069e45777e5a9110f0daeda3768f6299d5b0` | 320 | 78/80, 77/80, 74/80, 77/80 |
| `nobel_qwen3_32b` | `data/nobel_questions.json` | 1.0.1 | `8478b0207fe85305a1b01ccfd8d77a9a408596cc4ad8a2de334f91f39f9ebbe0` | 384 | 54/96, 54/96, 50/96, 79/96 |
| `pooled_200_qwen3_32b` | concatenation | — | — | 800 (200 questions) | 196/200, 194/200, 194/200, 196/200 |

There were zero `needs_review` outputs across all 1,184 hosted records. The
pooled row is an exploratory secondary analysis; it has no manifest because it is
built by concatenating the three verified raw-output files. Per-set summaries and
paired comparisons are the primary outputs. The Nobel run is a separate
niche-domain pilot on a fresh 96-item set, not part of the pooled 200-item
analysis.

The first Nobel run used dataset v1.0.0 and is archived in
`dev_screening/nobel_v1_0_0_archive/` (raw JSONL, manifest, summary, per-item
CSV, hashes). The final run above used v1.0.1, which added two alias forms after
the audit; the A/B/C raw outputs are identical between the two runs, eight D
outputs differ only in verbosity with unchanged choices and statuses, and the
only status changes are `nl_012` A/B/C and `nl_077` C from incorrect to correct.

To rebuild pooled outputs:

```bash
.venv/Scripts/python.exe -c "from pathlib import Path; Path('results/raw_outputs/pooled_200_qwen3_32b.jsonl').write_bytes(b''.join(Path(f'results/raw_outputs/{n}.jsonl').read_bytes() for n in ['pilot_qwen3_32b','challenge_qwen3_32b','hard_qwen3_32b']))"
.venv/Scripts/python.exe experiments/analyze_results.py --run-name pooled_200_qwen3_32b
```

## Smoke test (`smoke_test/`)

Two questions (`geo_01`, `geo_02`) × four conditions with
`Qwen/Qwen2.5-0.5B-Instruct` on CPU. Pipeline validation only, not a scientific
result. Files: `raw_outputs/smoke_local_2q.jsonl` and manifest, `metrics/`,
`figures/`.

## Historical local fallback (`fallback_local_qwen2_5_0_5b/`)

A full 60-question × 4-condition run of `Qwen/Qwen2.5-0.5B-Instruct` (float32,
CPU, greedy decoding) made with the original 60-item dataset and the earlier
exact-match evaluator. It validates the 240-call path and is secondary,
historical evidence; its metrics should not be compared directly to the current
hosted numbers because both the dataset version and evaluator changed. Console
transcript: `fallback_local_qwen2_5_0_5b_run.log`.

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
