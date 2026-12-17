# Knowledge Expression Behavioral Pilot

This project is a small behavioral experiment on one question: when a language
model fails to answer a factual question under direct questioning, can a
different formulation of the same question get it to express the correct
answer?

We put the same model on the same facts under four conditions. Condition A asks
the question directly. Condition B asks a paraphrased version of the question.
Condition C gives a sentence with the answer blanked out (a cloze). Condition D
shows the direct question together with four candidate answers and asks the
model to pick one. The model, the facts, the decoding settings, and the scoring
rules stay fixed; only the wording of the task changes.

Two terms carry the results, so they are defined here once.

- **Strict accuracy** is the share of questions scored `correct`, with outputs
  flagged `needs_review` counted as not correct. No output in the final hosted
  runs needed that flag, so strict accuracy and plain accuracy are the same
  numbers below.
- **Recovery rate** is the share of questions that failed under condition A
  (strict status `incorrect`) that were then scored `correct` under another
  condition. Its denominator is the number of direct-QA failures, not the
  full item set.

The short answer: on a fresh 96-item Nobel-laureate set where direct QA was
below ceiling, paraphrase and cloze recovered few direct failures (5/42 and
8/42), while four-option multiple choice recovered most of them (35/42). Six of the 42
direct failures failed every format. These are facts about what
this model produced under these prompts. They are not evidence about how or
where knowledge is stored inside the model.

## Status (2026-12-17)

| Item | Status |
| --- | --- |
| Dataset, code, prompt conditions, evaluator, metrics, figures, tests | Implemented; 49 unit tests pass |
| Hosted general-knowledge runs with endpoint model id `agent-model` (operator-reported `Qwen/Qwen3-32B`, fp8) | **Completed** on three frozen sets: 60 + 60 + 80 items (800 records) |
| Pooled exploratory analysis (200 items) | Computed from the three final raw-output files |
| Direct-only screening of two niche domains | **Completed**: 40 US county-seat candidates, 48 Nobel-laureate candidates |
| Nobel niche pilot with the same hosted model | **Completed** on a fresh 96-item set (384 records; dataset v1.0.1) |
| Local fallback run (`Qwen/Qwen2.5-0.5B-Instruct`, CPU) | Pipeline validation only; historical dataset and evaluator revision, not a result |
| Independent human review of datasets or scores | **Not performed** |
| Offline dataset validity audit of the Nobel set against the official API | Passed, 0 failures (see "Screening and the Nobel set") |

## The four conditions

| Condition | Name | User input | System instruction |
| --- | --- | --- | --- |
| A | Direct QA | direct question | Answer the question with a short, direct answer. Do not explain. |
| B | Paraphrase | paraphrased question | Same system instruction as A |
| C | Cloze | statement with one `____` blank | Complete the sentence with the missing word or phrase. Reply with only the missing text. Do not explain. |
| D | Multiple choice | direct question plus four labelled options | Choose the single best answer. Reply with only the letter of the correct option. Do not explain. |

Conditions A and B share their system instruction on purpose, so the difference
between them comes only from the question wording. One example item, from the
Nobel set (item `nl_001`, Physiology or Medicine 1924, answer "Willem
Einthoven"):

```text
A: Who won the Nobel Prize in Physiology or Medicine in 1924?
B: Who was awarded the Nobel Prize in Physiology or Medicine in 1924?
C: The Nobel Prize in Physiology or Medicine in 1924 was awarded to ____.
D: Who won the Nobel Prize in Physiology or Medicine in 1924?

   A. Robert W. Holley
   B. Willem Einthoven
   C. Ralph M. Steinman
   D. Sir Alexander Fleming
```

The four multiple-choice options are the canonical answer plus three
same-category distractors. They are shuffled per question with a seed derived
from the question id:
`s = int.from_bytes(sha256(f"20261217:D:{question_id}").digest()[:8], "big")`,
then `random.Random(s).shuffle([answer, *distractors])`. The order is
independent of the model, the correct option is never marked in the prompt, and
free-form prompts contain no accepted alias.

Every hosted request used the same decoding settings: `temperature=0.0`,
`top_p=1.0`, `seed=20261217`, `chat_template_kwargs.enable_thinking=false`
(Qwen3 thinking mode disabled), `max_tokens` 32 for A/B/C and 16 for D,
`stream=false`, sequential requests, one sample per prompt.

## Model and endpoint

The primary model is a hosted OpenAI-compatible endpoint (standard-library
HTTP client, no vendor SDK). The endpoint reports the model id `agent-model`.
Operator-provided metadata says the weights are `Qwen/Qwen3-32B` at revision
`9216db5781bf21249d130ec9da846c4624c16137`, fp8, served by vLLM 0.34.0 with
`max-model-len` 12288 and four generation streams. Those details come from the
operator and were not independently verified here. The base URL in
`config.yaml` is an ephemeral Cloudflare quick tunnel; it changes when the
tunnel restarts. The API key is read at runtime from `PILOT_API_KEY` or, if
that is unset, from `~/.informed_pcg_api_key`, and is never written to config,
logs, manifests, results, or documentation.

The historical local fallback run (`results/fallback_local_qwen2_5_0_5b/`) used
`Qwen/Qwen2.5-0.5B-Instruct` on CPU with the original 60-item dataset and the
earlier exact-match evaluator. It validates the pipeline and is not mixed into
any hosted analysis.

## Datasets

Four datasets share one schema: `id`, `domain`, `direct_question`,
`paraphrase_question`, `cloze_statement`, `answer`, `aliases`, three
`distractors`, and a `source` pointer. Details are in
[`data/README.md`](data/README.md).

| File | Version | Items | Domains | SHA-256 |
| --- | --- | --- | --- | --- |
| `data/questions.json` | 1.2.0 | 60 | 15 each | `52db0e1f12da37a8acb479e03a99f2b3677880e2b2ece35a221dfbfe1a1f81e5` |
| `data/challenge_questions.json` | 1.1.0 | 60 | 15 each | `4eba8a6a980fb38815428bbbd1dd5ca313870b4d190040d748ff20c24791b901` |
| `data/hard_questions.json` | 1.2.0 | 80 | 20 each | `840c99e5ccdf095b730f351f0cab069e45777e5a9110f0daeda3768f6299d5b0` |
| `data/nobel_questions.json` | 1.0.1 | 96 | 16 per prize category | `8478b0207fe85305a1b01ccfd8d77a9a408596cc4ad8a2de334f91f39f9ebbe0` |

The first three sets are author-curated general knowledge across geography,
science, history, and general knowledge. Each item names a standard reference
such as Encyclopaedia Britannica or IUPAC, but no source was fetched and
line-audited, and no independent human reviewer read the items. They are
curated non-random samples, not a benchmark. They were built in sequence: the
original 60 appeared to be near ceiling, the 60-item challenge set was added,
and the 80-item hard set was added when the challenge set was also near
ceiling. All three sets are reported, including the easy ones.

The fourth set is the Nobel-laureate set described in the next section. It was
built by script from the official Nobel Prize laureates API and is the only set
with programmatic source verification.

### Revisions

All changes were made before the final hosted runs, and every affected set was
rerun end to end.

- `questions.json` v1.1.0 added the aliases "Egyptian" and "ancient Egyptian"
  to `his_02` after a hosted run rejected a correct sentence answer. v1.2.0
  changed four year-answer cloze statements to "in the year ____" because "in
  ____" also accepted a place ("the North Atlantic Ocean" for the Titanic item).
- `challenge_questions.json` v1.1.0 applied the same cloze wording fix to
  `chis_02` and `chis_06`.
- `hard_questions.json` v1.1.0 reworded `hgeo_10` to "Which strait lies between
  Ellesmere Island and Greenland?" because the original "northern Canada"
  wording was ambiguous between Nares Strait and Davis Strait. v1.2.0 applied
  the cloze wording fix to `hhis_09` and `hhis_10`.
- `nobel_questions.json` v1.0.1 added middle-initial alias forms (for example
  "Hans A. Bethe" to `nl_077`) and the shortened name "Abiy Ahmed" to `nl_012`
  after an audit of the first run found two correct answers scored incorrect.
  The v1.0.0 dataset, raw outputs, manifest, metrics, and hashes are archived
  under `results/dev_screening/nobel_v1_0_0_archive/`, and the set was rerun on
  v1.0.1. Between the two runs the A/B/C raw outputs are identical, eight D
  outputs differ only in verbosity with unchanged choices and statuses, and the
  only status changes are `nl_012` A/B/C and `nl_077` C from incorrect to
  correct.
- The evaluator was changed before the final runs from exact-match scoring to
  local alias-containment scoring with local negation scope and dotted-initialism
  normalization. The rules are summarized under "Evaluation" and in
  [`src/evaluation.py`](src/evaluation.py).

## Screening and the Nobel set

The three general-knowledge sets left too few direct failures to study
recovery: 4 of 200 items. To get a usable denominator we screened two
structured, verifiable domains direct-only, using the condition-A system prompt,
`max_tokens=32`, and no options. Candidates and raw outputs are in
`results/dev_screening/`.

| Candidate domain | Screened | Correct | Failed | Failure rate | Decision |
| --- | --- | --- | --- | --- | --- |
| US county seats | 40 | 2 | 38 | 95.0% | Rejected: nearly all answers were missing, not present in another form |
| Nobel laureates (year × category) | 48 | 23 | 25 | 52.1% | Accepted: in the target difficulty band |

County-seat correctness was scored by the deterministic alias matcher and no
correction was needed. The Nobel outputs scored 18/48 correct by string
matching; five more outputs named the right laureate in a form missing from the
accept list and were counted correct after inspection: `nob_004` ("Karl Manne
Georg Siegbahn" for Manne Siegbahn), `nob_014` ("Peter D. Mitchell"),
`nob_019` ("Corneille Jean François Heymans"), `nob_027` ("Pearl S. Buck"), and
`nob_047` ("Richard Thaler"). An offline check against the API record confirms
that all five contain the laureate's given name and family name, that four
equal the API known or full name or a deterministic name variant, and that
"Pearl S. Buck" adds a middle initial to the API name "Pearl Buck".

All 48 screened Nobel items were discarded. The evaluation set excludes every
screened year-category pair and every screened laureate; a recomputed check
finds 0 overlapping pairs, 0 overlapping canonical names, and 0 screened names
equal to an evaluation alias.

The evaluation set `data/nobel_questions.json` v1.0.1 holds 96 items, 16 per
category across Physics, Chemistry, Physiology or Medicine, Literature, Peace,
and Economic Sciences. It is generated deterministically (seed 20261217) from
the official API (`https://api.nobelprize.org/2.1/laureates`, response cached at
`results/dev_screening/nobel_laureates_raw.json`, accessed 2026-12-17). An item
is included only if the laureate is a person, received the prize, held portion
1, and was the only laureate entry in that year and category, with years in
1901–2020. The observed years are 1901–2019. The questions use the templates
shown above; distractors are three same-category laureates from another year
with a different surname. The canonical answer is always accepted; the other
aliases are deterministic name variants generated from the API name fields,
plus the curated form "Abiy Ahmed" for `nl_012`.

`experiments/audit_nobel_dataset.py` checks the dataset offline against the
cached API record and the final raw outputs. It passes with 0 failures:

- **Sole-laureate status.** For all 96 items, the year-category has exactly one
  laureate entry in the API record when persons and organisations are both
  counted. No item shares its prize with another laureate, so no question has a
  second legitimate winner that the scoring could reject.
- **Names and templates.** Every answer equals the API known name of that single
  laureate; the A/B/C templates are exact; each cloze has one blank.
- **Aliases.** All 96 alias lists equal the deterministic variant output of the
  builder rule.
- **Distractors.** All 288 are same-category API laureates from another year
  with a different surname, none was screened, and none collides with an answer
  or alias.
- **Option order in the run.** For all 96 condition-D records, the stored option
  order, shuffle seed, correct letter, prompt text, and `max_tokens=16` match
  the documented scheme.

The audit report is
`results/dev_screening/nobel_dataset_validity_audit.txt`. It is a programmatic
check against the cached API record; it is not an independent human review.

**This selection matters for interpretation.** The Nobel set is a deliberately
difficulty-enriched evaluation, not a representative factual-knowledge
benchmark. The domain was chosen because a direct-only screen failed 25 of 48
items, and then a fresh, disjoint 96 items were drawn. The set's direct-QA
failure rate (42/96 = 43.8%) and its recovery rates describe this selected
slice. They do not estimate how often the model fails on arbitrary facts.

## Evaluation

Scoring is deterministic and rule-based, with no model judge. Full code is in
[`src/evaluation.py`](src/evaluation.py).

Text is normalized before matching: Unicode NFKD with diacritics removed and
lowercased; `&` becomes `and`; dotted initialisms collapse ("U.S." becomes
"us"); punctuation becomes spaces except decimal points between digits; numeric
tokens are canonicalized ("7.0" becomes "7"); whitespace collapses; one leading
article is removed when other tokens remain.

For free-form answers (A, B, C), an output is `correct` when its normalized full
text contains an accepted answer alias as a whole phrase, contains no listed
distractor, and does not locally negate the alias. "Locally" means a negation
cue within the four tokens before the alias, with a contrast word ("but",
"however", "though", "although") resetting earlier cues, or a direct predicate
right after the alias ("is not the answer", "was incorrect"). An output that
contains the alias together with a listed distractor, or that negates the alias
locally, is flagged `needs_review`. An output with no alias is `incorrect`.

For multiple choice (D), explicit option letters are parsed first ("B", "B.",
"(B)", "B. Canberra", "Answer: B", and similar); if no letter is present, a
unique exact or unambiguous option-text match is used. Conflicting letters or
unparseable text flag `needs_review`. The selection is `correct` only when its
option index equals the known correct index.

`needs_review` is a screening flag, not a human judgment. All analyses count it
as non-correct and report it separately. There were zero `needs_review` outputs
in all 1,184 hosted records (800 general-knowledge and 384 Nobel).

## Metrics and statistical tests

Let `n_c` be the number of questions under condition `c`.

- **Strict accuracy** is `correct_c / n_c`, reported with counts and a 95%
  Wilson score interval.
- **Consistency pattern** is a four-character string in A,B,C,D order: `C` for
  correct, `I` for incorrect, `R` for needs_review. The dominant pattern on the
  Nobel set is `IIIC`: wrong under all three free-form formats, correct under
  multiple choice.
- **Recovery** uses the direct-QA failures as its denominator: questions with
  strict status `incorrect` under A (none had `needs_review`). The numerator for
  an alternative is the number of those questions scored `correct` under it.
  "Any of B/C/D" counts a question once if at least one alternative recovered
  it.
- **Paired comparisons** report the difference in strict accuracy in percentage
  points (first condition minus second) with a 95% paired percentile bootstrap
  interval (10,000 resamples of questions, seed 20261217), an exact two-sided
  McNemar test on the discordant questions, and a Holm-Bonferroni adjustment
  across the six pairwise comparisons within a run. The bootstrap resamples
  questions, not condition records, so each resample keeps the four conditions
  of a question together.

Questions are paired across conditions, discordant pairs are assumed
exchangeable under the null, and questions are treated as independent. The item
sets are curated and non-random, so the p-values are descriptive. The exact
McNemar and bootstrap code can be read in [`src/analysis.py`](src/analysis.py).

## Results

### General-knowledge sets: a ceiling

Intervals are 95% Wilson score intervals. The pooled row combines the three
sets and is an exploratory secondary analysis; per-set results are the primary
record.

| Set | n | A Direct QA | B Paraphrase | C Cloze | D Multiple choice |
| --- | --- | --- | --- | --- | --- |
| Original | 60 | 60/60 | 60/60 | 60/60 | 59/60 |
| Challenge | 60 | 58/60 | 57/60 | 60/60 | 60/60 |
| Hard | 80 | 78/80 | 77/80 | 74/80 | 77/80 |
| Pooled (exploratory) | 200 | 196/200 = 98.0% (95.0–99.2) | 194/200 = 97.0% (93.6–98.6) | 194/200 = 97.0% (93.6–98.6) | 196/200 = 98.0% (95.0–99.2) |

Pooled accuracy spans one percentage point across conditions. No paired
comparison survives Holm correction; the largest pooled difference is 1 point
with exact p = 0.688. Four questions failed direct QA (`cgeo_09`, `cgeo_13`,
`hgeo_10`, `hgeo_18`, all geography). All four were recovered by at least one
alternative, and all four by multiple choice, but that denominator of 4 gives a
95% Wilson interval of 51–100% for any-alternative recovery; by alternative it
is B 2/4 (15–85%), C 3/4 (30–95%), and D 4/4. Every one of the 20 non-correct
outputs across the three sets was inspected against its item and is a genuine
wrong answer, not a parsing artifact. `hgeo_10` and `hgeo_18` are borderline
judgment calls and are discussed in [`REPORT.md`](REPORT.md).

This ceiling is the main finding of the general-knowledge runs: a strong 32B
model with near-complete recall on standard and long-tail curated facts leaves
too few direct failures (4/200) to estimate recovery usefully. The Nobel set
was built to answer that problem.

### Nobel set: accuracy and recovery

Run `nobel_qwen3_32b` completed 384/384 records on dataset v1.0.1 from
11:51:56 to 11:55:49 UTC on 2026-12-17, with zero `needs_review` outputs.

| Condition | Correct/96 | Strict accuracy (95% CI) | Incorrect |
| --- | --- | --- | --- |
| A Direct QA | 54/96 | 56.2% (46.3–65.7) | 42 |
| B Paraphrase | 54/96 | 56.2% (46.3–65.7) | 42 |
| C Cloze | 50/96 | 52.1% (42.2–61.8) | 46 |
| D Multiple choice | 79/96 | 82.3% (73.5–88.6) | 17 |

D is 26.0 percentage points above A. Its accuracy is far above the 25%
uniform-guessing baseline (exact one-sided binomial p = 6.9e-32), but that
number is descriptive only: the four options are same-category laureates, not
exchangeable random guesses, so the model's chance rate is not 25%.

Recovery among the 42 direct-QA failures:

| Alternative | Recovered | Rate (95% CI) | Question IDs |
| --- | --- | --- | --- |
| B Paraphrase | 5/42 | 11.9% (5.2–25.0) | `nl_003`, `nl_051`, `nl_065`, `nl_079`, `nl_094` |
| C Cloze | 8/42 | 19.0% (10.0–33.3) | `nl_003`, `nl_020`, `nl_021`, `nl_037`, `nl_054`, `nl_066`, `nl_077`, `nl_094` |
| D Multiple choice | 35/42 | 83.3% (69.4–91.7) | all direct failures except the six below and `nl_079` |
| Any of B/C/D | 36/42 | 85.7% (72.2–93.3) | all except the six below |
| None | 6/42 | 14.3% | `nl_013`, `nl_015`, `nl_030`, `nl_081`, `nl_083`, `nl_088` |

`nl_079` is the only direct failure recovered by a free-form alternative (B)
without also being recovered by D. The six questions that failed in every
condition were `nl_013` (Lord Todd, Chemistry 1957), `nl_015` (Maurice Allais,
Economic Sciences 1988), `nl_030` (Bruce Merrifield, Chemistry 1984), `nl_081`
(René Cassin, Peace 1968), `nl_083` (Wangari Maathai, Peace 2004), and `nl_088`
(Yasunari Kawabata, Literature 1968). On each, the model gave a different wrong
name in every format, including multiple choice.

Paired comparisons:

| Comparison | Difference (pp) | Bootstrap 95% CI | Discordant pairs | Exact p | Holm p |
| --- | --- | --- | --- | --- | --- |
| A − B | 0.0 | [−6.2, +6.2] | 5 / 5 | 1.000 | 1.000 |
| A − C | +4.2 | [−5.2, +13.5] | 12 / 8 | 0.503 | 1.000 |
| A − D | −26.0 | [−38.5, −13.5] | 10 / 35 | 0.00025 | 0.00099 |
| B − C | +4.2 | [−4.2, +12.5] | 11 / 7 | 0.481 | 1.000 |
| B − D | −26.0 | [−37.5, −13.5] | 9 / 34 | 0.00017 | 0.00085 |
| C − D | −30.2 | [−40.6, −18.8] | 5 / 34 | 2.4e-06 | 1.5e-05 |

Discordant pairs are (first correct, second incorrect) / (first incorrect,
second correct). A vs D, B vs D, and C vs D survive Holm correction. A, B, and C
do not differ detectably.

Consistency over the 96 questions: `CCCC` 36 (37.5%), `IIIC` 25 (26.0%),
`IICC` 6, `IIII` 6, `CCCI` 5, `CCIC` 5, `CCII` 3, `CIIC` 2, `CIII` 2, `ICCC` 2,
`ICIC` 2, `CICC` 1, `ICII` 1. That is 42 questions (43.8%) with the same outcome
in all four conditions, 54 (56.3%) with a mixed outcome, and 13 distinct
patterns. Ten questions were correct under direct QA but wrong under multiple
choice: `nl_022`, `nl_026`, `nl_038`, `nl_040`, `nl_046`, `nl_050`, `nl_063`,
`nl_072`, `nl_075`, `nl_087`. Every one of those D outputs is an explicit
option letter pointing to a listed distractor; for example, `nl_040` answers
"Amartya Sen" under A and chooses "A. Dale T. Mortensen" under D.

Per-category accuracy (correct out of 16 per cell; the last column is the
number of that category's direct-QA failures recovered under at least one
alternative):

| Category | A | B | C | D | A failures recovered |
| --- | --- | --- | --- | --- | --- |
| Physics | 5 | 7 | 7 | 16 | 11/11 |
| Chemistry | 9 | 8 | 7 | 12 | 5/7 |
| Physiology or Medicine | 7 | 8 | 7 | 12 | 9/9 |
| Literature | 10 | 10 | 10 | 14 | 5/6 |
| Peace | 8 | 8 | 8 | 14 | 6/8 |
| Economic Sciences | 15 | 13 | 11 | 11 | 0/1 |

Economic Sciences is the only category where D is below A (11 vs 15). Each cell
holds 16 items, so these figures are descriptive and noisy.

### Audits of the Nobel outputs

- **D failures.** All 17 wrong multiple-choice outputs are explicit option
  letters pointing to a listed distractor, including two letter-only outputs
  (`nl_081` "C.", `nl_087` "A."). None is an option-parsing artifact. The
  selected letter equals the correct letter in zero of the 17 cases.
- **A failures.** None of the 42 direct-QA failures contains the correct
  laureate in any accepted form. They are wrong names, wrong prize associations,
  or false "not awarded" claims. One output (`nl_021` A) was cut at the 32-token
  limit mid-sentence while heading toward the right name; even it did not
  produce the name.
- **Truncation.** Fourteen A/B/C outputs hit the token limit (4 A, 8 B, 2 C).
  Twelve scored incorrect; two (`nl_034` A and B) scored correct because the
  accepted name appeared before the cut in a sentence naming it as the winner.
- **Lenient scoring.** Six correct-scored free-form outputs name the accepted
  laureate alongside a different second laureate who is not one of the item's
  distractors: `nl_012` C, `nl_035` A/B/C, `nl_051` B, `nl_079` B. The
  deterministic evaluator accepts them because the alias is present without a
  listed distractor or local negation. If all six were scored not correct,
  accuracy would be A 53/96, B 51/96, C 48/96, D 79/96; the A–D gap would stay
  26 points.

Raw outputs and their full evaluation records for all 384 records are in
`results/raw_outputs/nobel_qwen3_32b.jsonl`; the same records are rendered
readably in the review bundle.

## What these results establish and what they do not

**Supported, for this model, these items, and these prompts:**

- Below ceiling, task formulation changes accuracy by a large margin in one
  direction: four-option multiple choice recovers 35 of 42 direct-QA failures,
  and its accuracy is 26.0 points above direct QA. Paraphrase and cloze recover
  much less (5/42 and 8/42). The A–D, B–D, and C–D differences survive Holm
  correction; no difference between A, B, and C is detectable.
- The most common outcome among direct failures is the pattern `IIIC` (25 of
  42): the model cannot produce the name in any of the three free-form formats
  but selects it correctly from four same-category names.
- Formulation effects go in both directions on individual facts: ten items are
  correct under A and wrong under D, and Economic Sciences favors A over D.
- Six facts failed under all four conditions. The simplest reading is that those
  facts were unavailable to the model under every prompt tested, but the design
  cannot separate missing knowledge from a retrieval failure that no prompt
  overcame.
- On the three general-knowledge sets the model is near ceiling (97–98% pooled
  across conditions); the ceiling, not a task effect, limits what can be learned
  from those items.

**Not supported by these results:**

- That the model stores the recovered facts parametrically, or that
  multiple-choice recovery reveals hidden knowledge. Condition D puts the
  correct name among four same-category names. Recognition, familiarity with
  the names, and elimination are not separated from recall, and no control in
  this pilot holds option exposure constant.
- That the meaning of a direct-QA failure is fixed. Each prompt was decoded
  once with greedy decoding; another wording or a sampled response could behave
  differently.
- That paraphrase or cloze never help. They recovered 5 and 8 of 42 direct
  failures, with wide intervals, and the design has one paraphrase and one
  cloze per fact.
- That the measured failure rate generalizes. The Nobel set was selected
  because its domain failed a direct-only screen, so 43.8% is the failure rate
  of a difficulty-enriched slice, not of arbitrary factual questions.
- Anything about other models, other prize domains, shared or organizational
  prizes, other years, other languages, or other prompt wordings.

**Not studied in this pilot:**

- A second model. Only one hosted model was tested. The local 0.5B fallback is
  pipeline history, not a comparable second data point.
- Blind human adjudication of outputs, or human review of dataset items,
  aliases, and distractors. All audits are the authors' own inspection plus
  deterministic scripts.
- Controls that separate recognition from recall in condition D: reversed or
  repeated option orders, confidence or probability judgments over the options,
  candidate names shown without a multiple-choice instruction, and distractors
  of varying familiarity.
- Multiple paraphrases and multiple cloze positions per fact, so condition
  effects are not tied to one wording per item.
- Sampling variance. Each prompt was decoded once greedily; greedy outputs on
  the shared server were not byte-identical across two runs (eight D outputs
  changed verbosity with unchanged choices), so bitwise reproducibility is not
  assumed.
- Pretraining contamination. The facts are widely published; whether they
  appear in the model's training data, and in what form, was not measured.
- Internal representations. No activation, probe, or causal experiment was run;
  the project observes input-output behavior only.

## Limitations

The full list is in [`limitations.md`](limitations.md). The ones that most
affect interpretation are:

- **Behavioral, not internal.** A correct answer under one prompt shows the
  model can produce that string under that prompt. It does not show the fact is
  stored, where it is stored, or whether the model "knows" it in a stronger
  sense.
- **One model, one server.** Model identity is operator-reported and served
  through a shared, ephemeral endpoint.
- **The general sets are easy and non-random**, and were revised after
  observing earlier outputs; the pooled analysis is exploratory.
- **The Nobel set is difficulty-enriched by selection.** Its items were drawn
  fresh and disjoint from screening, which protects the evaluation facts, but
  the choice of domain was informed by screening failure. Shared prizes,
  organisations, and years after 2020 are excluded. The 96 items have no
  independent human audit of wording, aliases, or distractor plausibility; the
  API record grounds names, years, and categories.
- **Scoring is rule-based and was not validated against human labels.** Alias
  containment accepts a correct name alongside an unlisted second name (six
  Nobel records), misses valid forms absent from the alias list, and uses a
  heuristic for local negation. Sensitivity to the six lenient records is
  reported above and leaves the main gap unchanged.
- **Task difficulty is unequal.** Condition D supplies candidates; cloze gives
  local syntactic context. Higher accuracy in one condition is not by itself
  evidence of a different representation.
- **Cells are small.** Per-category cells hold 16 items, the six all-condition
  failures are a handful, and the free-form recovery estimates rest on 5 and 8
  events with wide intervals.
- **No sampling variance.** Greedy decoding gives one output per prompt; a
  single near-boundary response can move a category cell or a discordant count.

## Repository layout

```text
.
├── README.md
├── REPORT.md
├── limitations.md
├── requirements.txt
├── config.yaml
├── data/                  # four datasets and data/README.md
├── src/                   # dataset, prompt_conditions, evaluation, model, analysis
├── experiments/           # run_experiment, analyze_results, screen_candidates,
│                          # build_nobel_dataset, audit_nobel_dataset
├── tests/                 # 49 pytest tests
└── results/
    ├── raw_outputs/       # hosted JSONL records and manifests
    ├── metrics/           # summary JSON and per-item CSV per run
    ├── figures/           # four PNG figures per run
    ├── dev_screening/     # candidate pools, screening outputs, audits,
    │                      # Nobel v1.0.0 archive, dataset validity audit
    ├── smoke_test/
    └── fallback_local_qwen2_5_0_5b/
```

`REPORT.md` holds the detailed experimental report; `limitations.md` holds the
full list of limitations; `results/README.md` describes the result files;
`review_bundle/` holds the complete artifact bundle, and
`REVIEW_PACKET_SINGLE.txt` is a condensed single-file version of it.

## Reproducing the pipeline

Tested on Windows 10 with Python 3.11.4, CPU-only PyTorch 2.6.0, Transformers
4.57.3, numpy 1.26.4, pandas 2.3.1, scipy 1.15.3, matplotlib 3.9.2, and pytest
8.3.5.

```bash
py -3.11 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

On Linux or macOS use `.venv/bin/python`. No API key is needed for unit tests,
analysis, the dataset audit, or the local model.

Validate data and prompts without model calls:

```bash
.venv/Scripts/python.exe experiments/run_experiment.py --dry-run
```

Hosted runs (the endpoint must be up and the key available through
`PILOT_API_KEY` or `~/.informed_pcg_api_key`; pass `--base-url` if the tunnel
URL changed):

```bash
.venv/Scripts/python.exe experiments/run_experiment.py --overwrite
.venv/Scripts/python.exe experiments/run_experiment.py --dataset data/challenge_questions.json --run-name challenge_qwen3_32b --overwrite
.venv/Scripts/python.exe experiments/run_experiment.py --dataset data/hard_questions.json --run-name hard_qwen3_32b --overwrite
.venv/Scripts/python.exe experiments/run_experiment.py --dataset data/nobel_questions.json --run-name nobel_qwen3_32b --overwrite
```

Recompute metrics from stored raw outputs without model calls:

```bash
.venv/Scripts/python.exe experiments/analyze_results.py --run-name pilot_qwen3_32b
.venv/Scripts/python.exe experiments/analyze_results.py --run-name challenge_qwen3_32b
.venv/Scripts/python.exe experiments/analyze_results.py --run-name hard_qwen3_32b
.venv/Scripts/python.exe experiments/analyze_results.py --run-name nobel_qwen3_32b
```

Pooled exploratory analysis (the three files have disjoint question ids, so
they are concatenated; the pooled file has no manifest, so it is a secondary
analysis):

```bash
.venv/Scripts/python.exe -c "from pathlib import Path; Path('results/raw_outputs/pooled_200_qwen3_32b.jsonl').write_bytes(b''.join(Path(f'results/raw_outputs/{n}.jsonl').read_bytes() for n in ['pilot_qwen3_32b','challenge_qwen3_32b','hard_qwen3_32b']))"
.venv/Scripts/python.exe experiments/analyze_results.py --run-name pooled_200_qwen3_32b
```

Rebuild the Nobel dataset from the cached API response and run the offline
validity audit (the builder refetches only if the cache is absent):

```bash
.venv/Scripts/python.exe experiments/build_nobel_dataset.py
.venv/Scripts/python.exe experiments/audit_nobel_dataset.py
```

Run the tests:

```bash
.venv/Scripts/python.exe -m pytest -q
```

The direct-only screening runner is `experiments/screen_candidates.py`; the
candidate pools and raw screening outputs are under
`results/dev_screening/`.

## Research integrity

- No model output is invented, edited, or simulated. Every record keeps the
  exact prompt, option order, decoded text, and response metadata, and the
  evaluation fields are derived from the stored text by deterministic rules.
- Every non-correct output in the final hosted runs was inspected by hand, and
  every D failure, A failure, truncation, and lenient output in the Nobel run is
  listed in `REPORT.md`.
- Dataset and evaluator revisions are disclosed in the dataset metadata and in
  the report, all final runs were regenerated after the revisions, and the
  superseded Nobel v1.0.0 run is archived rather than overwritten. The archived
  `hashes.txt` snapshot was written before the v1.0.1 rerun, so its line for
  `results/raw_outputs/nobel_qwen3_32b.jsonl` records the v1.0.0 state rather
  than the final file; the archived v1.0.0 copy matches that line. The caveat is
  reproduced in section 5.5 of `REVIEW_PACKET_SINGLE.txt`.
- The Nobel evaluation items exclude every screened year-category pair and
  laureate. The screening counts and the exclusion check can be recomputed from
  the files in `results/dev_screening/`.
- API keys are never written to config, manifests, logs, or outputs. If a key
  is pasted into a chat or otherwise exposed, rotate it after use.
- Recovery is described as recovery of expression under a formulation change,
  never as proof of stored or internal knowledge.
