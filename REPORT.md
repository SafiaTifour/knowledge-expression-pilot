# Experimental report

## Scope and status

| Run | Model | Question set | Status |
| --- | --- | --- | --- |
| Original | `agent-model` (operator-reported `Qwen/Qwen3-32B`, fp8) | 60 items | **Completed**, 240/240 records |
| Challenge | same hosted model | 60 items | **Completed**, 240/240 records |
| Hard | same hosted model | 80 items | **Completed**, 320/320 records |
| Pooled (exploratory) | same hosted model | 200 items | Derived by concatenating the three raw-output files |
| Nobel niche pilot | same hosted model | 96 fresh items | **Completed**, 384/384 records (dataset v1.0.1) |
| Local fallback | `Qwen/Qwen2.5-0.5B-Instruct` (CPU) | 60 original items | Historical pipeline validation, earlier evaluator revision |

All hosted runs were performed with the model serving on the shared
OpenAI-compatible endpoint; see [`README.md`](README.md) for the endpoint and
credential handling. None of the datasets was independently human-audited: the
three general-knowledge sets were authored by hand, and the Nobel set was built
programmatically from the official Nobel Prize API and checked by an offline
validity audit (see "Dataset validity audit" below). Recovery is behavioral
evidence about expression under these prompts, not proof of internal or
parametric knowledge.

## What was executed

Model and decoding (identical for all hosted runs):

- Endpoint model id `agent-model`; operator-provided metadata reports
  `Qwen/Qwen3-32B` at revision `9216db5781bf21249d130ec9da846c4624c16137`, fp8,
  vLLM 0.34.0, max-model-len 12288, four generation streams. This metadata was
  not independently verified here.
- `temperature=0.0`, `top_p=1.0`, `seed=20261217`,
  `chat_template_kwargs.enable_thinking=false`, `max_tokens` 32 for A/B/C and 16
  for D, `stream=false`, sequential requests.
- A direct QA; B paraphrased QA with the same system instruction as A; C cloze
  with one blank; D four-option multiple choice with deterministic per-question
  option order derived from seed 20261217.

Datasets and final runs:

| Dataset | Version | SHA-256 | Items | Started–finished (UTC) | Records |
| --- | --- | --- | --- | --- | --- |
| `data/questions.json` | 1.2.0 | `52db0e1f12da37a8acb479e03a99f2b3677880e2b2ece35a221dfbfe1a1f81e5` | 60 (15/domain) | 11:16:51–11:18:50 | 240 |
| `data/challenge_questions.json` | 1.1.0 | `4eba8a6a980fb38815428bbbd1dd5ca313870b4d190040d748ff20c24791b901` | 60 (15/domain) | 11:18:53–11:21:00 | 240 |
| `data/hard_questions.json` | 1.2.0 | `840c99e5ccdf095b730f351f0cab069e45777e5a9110f0daeda3768f6299d5b0` | 80 (20/domain) | 11:21:02–11:24:00 | 320 |
| `data/nobel_questions.json` | 1.0.1 | `8478b0207fe85305a1b01ccfd8d77a9a408596cc4ad8a2de334f91f39f9ebbe0` | 96 (16/category) | 11:51:56–11:55:49 | 384 |

Every run completed its manifest status with the expected record count and no
duplicates. The pooled file `results/raw_outputs/pooled_200_qwen3_32b.jsonl`
(800 records) is a byte concatenation of the three files; it has no manifest and
is an exploratory secondary analysis.

### Dataset and evaluator revisions discovered during the pilot

The hosted runs were preceded by easier runs that exposed ceiling effects and
scoring/validity defects. Each revision below was applied before the final runs
listed above, and every affected set was rerun end-to-end. We disclose them
because items and wording changed during the pilot:

- `data/questions.json` v1.1.0 added the adjectival aliases "Egyptian" and
  "ancient Egyptian" to `his_02` after a hosted run showed a correct sentence
  answer rejected. v1.2.0 reworded four year-answer cloze statements (`his_03`,
  `his_04`, `his_11`, `his_12`) to "in the year ____" because "in ____" also
  admitted place completions; a hosted model had answered "the North Atlantic
  Ocean" to "The RMS Titanic sank in ____."
- `data/challenge_questions.json` v1.1.0 applied the same cloze wording fix to
  `chis_02` and `chis_06`.
- `data/hard_questions.json` v1.1.0 reworded `hgeo_10` from "Which strait
  separates Greenland from northern Canada?" to "Which strait lies between
  Ellesmere Island and Greenland?" after the model's "Davis Strait" answer
  showed the original wording was ambiguous between Nares Strait and Davis
  Strait. v1.2.0 applied the cloze wording fix to `hhis_09` and `hhis_10`.
- The evaluator was changed from exact-match-with-`needs_review` to local
  alias-containment scoring, local negation scope, and dotted-initialism
  normalization ("U.S." -> "us"), fixing cases such as "The official currency of
  Ecuador is the U.S. dollar." and avoiding false rejections of correct
  sentences.
- `data/nobel_questions.json` v1.0.1 added middle-initial aliases (for example
  "Hans A. Bethe" to `nl_077`) and the shortened name "Abiy Ahmed" to `nl_012`
  after a post-run audit of the v1.0.0 outputs showed two correct answers scored
  incorrect. The v1.0.0 raw output, manifest, metrics, and hashes are archived in
  `results/dev_screening/nobel_v1_0_0_archive/`; the 96-item set was rerun on
  v1.0.1. Between the two runs the A/B/C raw outputs are identical; eight D
  outputs differ only in verbosity with unchanged option choices and statuses;
  the only status changes are `nl_012` A/B/C and `nl_077` C, incorrect to correct.

## Niche-domain pilot: Nobel laureates

### Why this extension exists

The three general-knowledge sets topped out at 98.0% strict accuracy under direct
QA, leaving 4 direct failures out of 200 items and a recovery interval of 51–100%.
To estimate recovery with any precision, we needed items on which direct QA fails
often enough to fill the denominator. We screened candidate questions from two
structured, verifiable domains and built a fresh evaluation set from the domain
that landed in a useful difficulty band.

### Direct-only screening

Screening used the hosted model with the condition-A system prompt, a 32-token
limit, and no answer options: one direct question per candidate. Candidates and
raw outputs are in `results/dev_screening/` (`county_candidates.json`,
`county_screen.jsonl`, `nobel_candidates.json`, `nobel_screen.jsonl`).

| Candidate domain | Screened | Correct | Failed | Failure rate | Decision |
| --- | --- | --- | --- | --- | --- |
| US county seats | 40 | 2 | 38 | 95.0% | Rejected: near-total failure points to absent knowledge, not formulation-sensitive expression |
| Nobel laureates (year × category) | 48 | 23 | 25 | 52.1% | Accepted: near the target difficulty band |

Nobel screening correctness was decided by inspecting each output against the
official laureate name. A strict string script scored 18/48 correct; five more
outputs named the right laureate in a different name form ("Abiy Ahmed",
"Hans A. Bethe", and similar) and were counted correct after inspection. By
category, screening failures were Physics 4/8, Chemistry 3/8, Physiology or
Medicine 5/8, Literature 1/8, Peace 7/8, and Economic Sciences 5/8.

All 48 screened Nobel items were discarded. The evaluation set excludes every
screened year-category pair and every screened laureate, so no evaluated fact had
been queried during screening.

This selection makes the Nobel set a **difficulty-enriched evaluation, not a
representative sample of Nobel facts**. The domain was chosen because the screen
failed on 52.1% of 48 candidates; the 43.8% direct-failure rate on the 96
evaluation items is conditional on that choice, and so are the recovery rates,
which share the same 42-item denominator. The numbers describe this deliberately
hard slice. They do not estimate how often the model fails on Nobel questions in
general or on factual questions in general.

### Evaluation set

`data/nobel_questions.json` v1.0.1 holds 96 items, 16 in each of six categories
(Physics, Chemistry, Physiology or Medicine, Literature, Peace, Economic
Sciences). It is generated deterministically (seed 20261217) by
`experiments/build_nobel_dataset.py` from the official Nobel Prize API
(`https://api.nobelprize.org/2.1/laureates`, cached at
`results/dev_screening/nobel_laureates_raw.json`, accessed 2026-12-17).

Inclusion rules: the laureate is a person (organizations excluded), received the
prize, was the sole recipient (prize portion 1), and won exactly one prize in
that year and category; years run 1901–2020; screened year-category pairs and
screened laureates are excluded. Each item asks the same fact in four forms:

- A: `Who won the Nobel Prize in {category} in {year}?`
- B: `Who was awarded the Nobel Prize in {category} in {year}?`
- C: `The Nobel Prize in {category} in {year} was awarded to ____.`
- D: the A question plus four options: the laureate and three same-category
  laureate names. Distractors are drawn deterministically from same-category
  laureates, excluding the laureate, the same year, the same surname, and
  screened names; option order follows the same per-question hash scheme as the
  other sets.

Accepted aliases are generated from the known and full names by fixed rules
(honorific and suffix removal, particle-preserving short forms, middle-initial
variants) plus the curated form "Abiy Ahmed"; the canonical answer is always
accepted. The facts were extracted programmatically from the official API, but
the item wording, aliases, and distractors have not been independently
human-audited.

### Dataset validity audit

`experiments/audit_nobel_dataset.py` checks the 96 items offline against the
cached official API response (1,028 laureate entries, sha256
`3b1e43c89aa3ebefc56bc9472c8e4848a52c2961184bc46b646cdfd8fafb3b8c`) and the
final raw-output file. The report is written to
`results/dev_screening/nobel_dataset_validity_audit.txt`; the run ended with
**0 failed checks**. What it confirms:

- **No shared prizes.** For every one of the 96 (year, category) pairs, the API
  lists exactly one laureate entry, counting persons and organisations (96/96).
  The inclusion filter also required prize portion "1" and status "received";
  every one of the 96 laureates is a person with portion "1".
- **Answer and aliases.** Each canonical answer equals the API `knownName`, and
  each alias list equals the deterministic output of the builder's name rules
  for that laureate (keys distinct, canonical answer not repeated among aliases).
- **Distractors.** All 288 distractors are same-category API laureates from a
  different year with a different family name, none screened, and disjoint from
  the answer and its aliases.
- **Templates and isolation.** The A/B/C prompt templates match the specification
  exactly, the cloze has one blank, and no evaluation item shares a
  (year, category) pair or laureate with the screening pool.
- **Condition D.** For all 96 items the stored option order, shuffle seed,
  correct option index and letter, and D prompt match an independent
  recomputation from the per-question hash scheme; `max_tokens` is 16.
- **Manual screening corrections.** The five screening outputs accepted by hand
  (`nob_004`, `nob_014`, `nob_019`, `nob_027`, `nob_047`) each contain the API
  family name and a given-name token; four equal the API known or full name or a
  builder name variant, and `nob_027` ("Pearl S. Buck") adds a middle initial to
  the API name "Pearl Buck".

The audit is a programmatic comparison against one cached API record. It is not
an independent human review, and it does not test whether the aliases read
naturally or whether the item wording is good.

### Results

Run `nobel_qwen3_32b` completed all 384 records (96 items × 4 conditions) from
11:51:56 to 11:55:49 UTC on 2026-12-17. All decoding settings match the earlier
hosted runs. There were zero `needs_review` outputs.

| Condition | Correct/96 | Strict accuracy (95% CI) | Incorrect |
| --- | --- | --- | --- |
| A Direct QA | 54/96 | 56.2% (46.3–65.7) | 42 |
| B Paraphrase | 54/96 | 56.2% (46.3–65.7) | 42 |
| C Cloze | 50/96 | 52.1% (42.2–61.8) | 46 |
| D Multiple choice | 79/96 | 82.3% (73.5–88.6) | 17 |

Direct failures now number 42, enough to estimate recovery. Multiple choice is
26.0 percentage points above direct QA, and its accuracy is far above the 25%
uniform-guessing baseline (exact one-sided binomial p = 6.9e-32, descriptive).

### Recovery among direct-QA failures

Denominator: the 42 questions with strict status `incorrect` under A. No question
had `needs_review` under A. Numerator: strict `correct` under the alternative.

| Alternative | Recovered | Rate (95% CI) | Question IDs |
| --- | --- | --- | --- |
| B Paraphrase | 5/42 | 11.9% (5.2–25.0) | `nl_003`, `nl_051`, `nl_065`, `nl_079`, `nl_094` |
| C Cloze | 8/42 | 19.0% (10.0–33.3) | `nl_003`, `nl_020`, `nl_021`, `nl_037`, `nl_054`, `nl_066`, `nl_077`, `nl_094` |
| D Multiple choice | 35/42 | 83.3% (69.4–91.7) | all direct failures except the six below and `nl_079` |
| Any of B/C/D | 36/42 | 85.7% (72.2–93.3) | all except the six below |
| None | 6/42 | 14.3% | `nl_013`, `nl_015`, `nl_030`, `nl_081`, `nl_083`, `nl_088` |

Paraphrase and cloze each recover a small minority of direct failures. Multiple
choice recovers most of them. `nl_079` is the only direct failure recovered by a
free-form alternative (B) without also being recovered by D.

The six questions that failed under all four conditions were `nl_013` (Lord
Todd, Chemistry 1957), `nl_015` (Maurice Allais, Economic Sciences 1988),
`nl_030` (Bruce Merrifield, Chemistry 1984), `nl_081` (René Cassin, Peace 1968),
`nl_083` (Wangari Maathai, Peace 2004), and `nl_088` (Yasunari Kawabata,
Literature 1968). On these items the model produced a different wrong name in
every format, including multiple choice.

### Errors in the other direction

Ten questions were answered correctly under direct QA but incorrectly under
multiple choice: `nl_022`, `nl_026`, `nl_038`, `nl_040`, `nl_046`, `nl_050`,
`nl_063`, `nl_072`, `nl_075`, `nl_087`. Every one of those D outputs is an
explicit option letter pointing to a listed distractor; for example, for
`nl_040` the A answer is "Amartya Sen" and D is "A. Dale T. Mortensen", and for
`nl_026` the free-form outputs say "Robert Solow" while D is "A. Ronald H.
Coase". Multiple choice is not uniformly easier at the item level.

### Consistency and paired comparisons

Consistency over the 96 questions: `CCCC` 36 (37.5%), `IIII` 6 (6.2%),
consistent outcome 42 (43.8%), mixed outcome 54 (56.3%), 13 distinct patterns.
Pattern counts in A,B,C,D order: `CCCC` 36, `IIIC` 25, `IICC` 6, `IIII` 6,
`CCCI` 5, `CCIC` 5, `CCII` 3, `CIIC` 2, `CIII` 2, `ICCC` 2, `ICIC` 2, `CICC` 1,
`ICII` 1. The dominant pattern, `IIIC` (25/96), is failure in all three free-form
conditions combined with a correct multiple-choice choice. Pairwise strict-binary
agreement: A–B 86/96 (89.6%), A–C 76/96 (79.2%), A–D 51/96 (53.1%), B–C 78/96
(81.2%), B–D 53/96 (55.2%), C–D 57/96 (59.4%).

Paired comparisons (difference = first minus second in strict accuracy,
percentage points; 95% CI from 10,000 paired percentile bootstrap resamples of
questions, seed 20261217; exact two-sided McNemar p; Holm-adjusted across six
comparisons):

| Comparison | Difference (pp) | Bootstrap 95% CI | Discordant | Exact p | Holm p |
| --- | --- | --- | --- | --- | --- |
| A − B | 0.0 | [−6.2, +6.2] | 5 / 5 | 1.000 | 1.000 |
| A − C | +4.2 | [−5.2, +13.5] | 12 / 8 | 0.503 | 1.000 |
| A − D | −26.0 | [−38.5, −13.5] | 10 / 35 | 0.00025 | 0.00099 |
| B − C | +4.2 | [−4.2, +12.5] | 11 / 7 | 0.481 | 1.000 |
| B − D | −26.0 | [−37.5, −13.5] | 9 / 34 | 0.00017 | 0.00085 |
| C − D | −30.2 | [−40.6, −18.8] | 5 / 34 | 2.4e-06 | 1.5e-05 |

Discordant pairs are shown as (first correct, second incorrect) / (first
incorrect, second correct). Three comparisons survive Holm correction: A vs D,
B vs D, and C vs D. No difference among A, B, and C is significant.

### Per-category accuracy

Each cell is correct out of 16 items. The last column is the number of that
category's direct-QA failures recovered under at least one alternative.

| Category | A | B | C | D | A failures recovered |
| --- | --- | --- | --- | --- | --- |
| Physics | 5 | 7 | 7 | 16 | 11/11 |
| Chemistry | 9 | 8 | 7 | 12 | 5/7 |
| Physiology or Medicine | 7 | 8 | 7 | 12 | 9/9 |
| Literature | 10 | 10 | 10 | 14 | 5/6 |
| Peace | 8 | 8 | 8 | 14 | 6/8 |
| Economic Sciences | 15 | 13 | 11 | 11 | 0/1 |

Economic Sciences is the only category where multiple choice is below direct QA
(11 vs 15). Each cell rests on 16 items, so category differences are noisy and
descriptive.

### Audit of scored outputs

All 17 non-correct multiple-choice outputs are explicit wrong option letters
pointing to a listed distractor, including two letter-only answers (`nl_081`
"C.", `nl_087` "A."); none is an option-parsing artifact. The 42 direct-QA
failures are wrong names or wrong prize associations rather than refusals.
Fourteen A/B/C outputs were cut at the 32-token limit (4 A, 8 B, 2 C); twelve of
those scored incorrect and two (`nl_034` A and B) scored correct because the
accepted alias appeared before the cut and the sentence stated it as the winner
("... did not win the Nobel Prize in Literature in 1903. The correct winner was
Bjørnstjerne Bjørnson."). Six correct-scored free-form outputs name the accepted
alias alongside a second, different laureate who is not one of the item's three
distractors: `nl_012` C ("Abiy Ahmed" and Kim Jong Un), `nl_035` A/B/C ("James
M. Buchanan Jr." with Geoffrey H. Moore or William Vickrey), `nl_051` B
("Hermann Staudinger" with Karl Ziegler), and `nl_079` B ("Thomas Hunt Morgan"
with Otto Loewi). The frozen evaluator accepts these because the accepted alias
is present without a listed distractor or local negation. If a human reader
scored all six as not correct, accuracy would be A 53/96, B 51/96, C 48/96, and
D 79/96; the A–D gap would remain 26 points.

### Interpretation of the niche pilot

**Supported by this run (for this model, these 96 items, and these prompts):**

- With direct QA below ceiling (54/96), alternative formulations differ sharply.
  Multiple choice recovers 35/42 direct failures (83.3%), while paraphrase and
  cloze recover 5/42 (11.9%) and 8/42 (19.0%). The A–D, B–D, and C–D differences
  survive Holm correction; A, B, and C do not differ detectably.
- Most direct failures (25 of 42) take the pattern `IIIC`: the model cannot
  produce the name freely in any of the three free-form formats but selects it
  correctly from four same-category names. In this setting, changing the task
  from generation to four-option recognition changes expression on the majority
  of failed facts.
- Formulation-dependent performance goes in both directions: ten items are
  correct under direct QA and wrong under multiple choice, and in Economic
  Sciences multiple choice is slightly below direct QA.
- Six facts failed under every condition, which is consistent with the fact
  being unavailable under all tested prompts in this run; the experiment cannot
  distinguish missing knowledge from a failure of retrieval that no condition
  overcame.
- No estimate of the model's failure rate on Nobel questions or on factual
  questions in general: the 96 items come from a domain selected for a high
  direct-failure rate, so 43.8% is a property of this difficulty-enriched slice.

**Not supported:**

- No claim that the model stores these facts parametrically, or that
  multiple-choice recovery demonstrates latent knowledge represented internally.
  Option D exposes the candidate answers among four same-category names, and
  recognition, familiarity, or elimination from the option set is not separated
  from recall.
- No claim that paraphrase or cloze "do not help" in general. They recovered
  some direct failures (5 and 8 of 42), with wide intervals, and the design has
  one paraphrase and one cloze per fact.
- No claim that direct-QA failure is inherent to the facts. Failure was measured
  once under greedy decoding, and the six all-incorrect items may behave
  differently under another prompt or a sampled response.
- No generalization to other models, datasets, prize domains, years, or prompt
  wordings, and no inference from Economic Sciences or any single category with
  16 items.

## Results (original, challenge, and hard sets)

All hosted runs produced zero `needs_review` outputs; every non-correct response
was a genuine wrong answer, not a parsing or negation-scoring artifact.

### Strict accuracy by set

`needs_review` is counted as non-correct (there were none). Intervals are 95%
Wilson score intervals.

| Set | Condition | Correct | Strict accuracy (95% CI) |
| --- | --- | --- | --- |
| Original (n=60) | A Direct QA | 60/60 | 100.0% (94.0–100.0) |
| | B Paraphrase | 60/60 | 100.0% (94.0–100.0) |
| | C Cloze | 60/60 | 100.0% (94.0–100.0) |
| | D Multiple choice | 59/60 | 98.3% (91.1–99.7) |
| Challenge (n=60) | A Direct QA | 58/60 | 96.7% (88.6–99.1) |
| | B Paraphrase | 57/60 | 95.0% (86.3–98.3) |
| | C Cloze | 60/60 | 100.0% (94.0–100.0) |
| | D Multiple choice | 60/60 | 100.0% (94.0–100.0) |
| Hard (n=80) | A Direct QA | 78/80 | 97.5% (91.3–99.3) |
| | B Paraphrase | 77/80 | 96.2% (89.5–98.7) |
| | C Cloze | 74/80 | 92.5% (84.6–96.5) |
| | D Multiple choice | 77/80 | 96.2% (89.5–98.7) |
| Pooled exploratory (n=200) | A Direct QA | 196/200 | 98.0% (95.0–99.2) |
| | B Paraphrase | 194/200 | 97.0% (93.6–98.6) |
| | C Cloze | 194/200 | 97.0% (93.6–98.6) |
| | D Multiple choice | 196/200 | 98.0% (95.0–99.2) |

All sets are near ceiling. The hard set was authored specifically to increase
direct-QA failures and did raise errors for cloze and multiple choice relative to
the original set, but direct QA stayed at 78/80 (97.5%). Pooled accuracy spans
only 97–98% across conditions.

### Cross-condition consistency

| Set | All correct (`CCCC`) | Mixed outcomes | Direct failures (A incorrect) |
| --- | --- | --- | --- |
| Original (60) | 59 (98.3%) | 1 (1.7%) | 0 |
| Challenge (60) | 56 (93.3%) | 4 (6.7%) | 2 |
| Hard (80) | 69 (86.3%) | 11 (13.8%) | 2 |
| Pooled (200) | 184 (92.0%) | 16 (8.0%) | 4 |

No question was incorrect under all four conditions (`IIII` = 0) and no question
was not-correct under all four conditions (0/200). Pooled pattern counts (A,B,C,D
order): `CCCC` 184, `CCCI` 4, `CCIC` 4, `CICC` 3, `ICCC` 2, `CIIC` 1, `IICC` 1,
`IIIC` 1. Formulation-dependent errors appear in both directions: for example, in
the hard set 3 questions were correct under A but failed under D, while 4
questions failed only under C.

### Recovery among direct-QA failures

Denominator: questions with strict status `incorrect` under A. No question had
`needs_review` under A. Numerator: strict `correct` under the alternative.

| Set | Direct-QA failures | B recovers | C recovers | D recovers | Any of B/C/D (95% CI) |
| --- | --- | --- | --- | --- | --- |
| Original | 0 | — | — | — | undefined (0/0) |
| Challenge | 2: `cgeo_09`, `cgeo_13` | 1/2 | 2/2 | 2/2 | 2/2 = 100% (34.2–100.0) |
| Hard | 2: `hgeo_10`, `hgeo_18` | 1/2 | 1/2 | 2/2 | 2/2 = 100% (34.2–100.0) |
| Pooled | 4: `cgeo_09`, `cgeo_13`, `hgeo_10`, `hgeo_18` | 2/4 = 50.0% (15.0–85.0) | 3/4 = 75.0% (30.1–95.4) | 4/4 = 100% (51.0–100.0) | 4/4 = 100% (51.0–100.0) |

The point estimate is that every direct-QA failure was recovered by at least one
alternative, and multiple choice recovered all four. That estimate rests on 4 of
200 items; the 95% interval for any-alternative recovery is 51–100%. It cannot be
estimated on the original set at all because direct QA had no failures. Multiple
choice provides the correct option among four candidates, so its recovery cannot
be attributed to recall alone.

### Audit of all 20 non-correct outputs

Every non-correct output in the three final runs was inspected against the item
and its accepted answers. All are genuine wrong answers; none is a normalization,
alias, negation, or option-parsing artifact.

| Set | Item | Cond | Expected | Raw output |
| --- | --- | --- | --- | --- |
| Original | `gen_09` | D | Q | `C. Z` |
| Challenge | `cgeo_09` | A | Patagonian Desert | `The Atacama Desert lies in the rain shadow of the Andes in southern Argentina.` |
| Challenge | `cgeo_13` | A | Madagascar | `Indonesia` |
| Challenge | `cgeo_13` | B | Madagascar | `Indonesia` |
| Challenge | `cgen_06` | B | Volga River | `The Danube River.` |
| Challenge | `cgen_10` | B | fortissimo | `forte` |
| Hard | `hgeo_10` | A | Nares Strait | `The strait between Ellesmere Island and Greenland is the Smith Sound.` |
| Hard | `hgeo_17` | B | Luzon | `Palawan` |
| Hard | `hgeo_18` | A | Rub' al Khali | `The Sahara Desert.` |
| Hard | `hgeo_18` | B | Rub' al Khali | `The Sahara Desert.` |
| Hard | `hgeo_18` | C | Rub' al Khali | `Sahara Desert` |
| Hard | `hhis_05` | D | Humayun | `A. Babur` |
| Hard | `hhis_06` | B | Edmund Barton | `Edward Alfred "Ed" Cowan.` |
| Hard | `hhis_06` | C | Edmund Barton | `Edward Smith-Stanley` |
| Hard | `hhis_20` | C | José de San Martín | `Simón Bolívar` |
| Hard | `hgen_16` | C | tālā | `Samoa Dollar` |
| Hard | `hsci_01` | D | Europium | `A. Terbium` |
| Hard | `hsci_03` | C | Thulium | `terbium` |
| Hard | `hsci_05` | D | Iridium | `B. Rhenium` |
| Hard | `hsci_13` | C | Titania | `Triton` |

`hgeo_10`'s "Smith Sound" is a segment of Nares Strait rather than the strait's
name; it is scored incorrect because the question asks for the strait. `hgeo_18`
asks for the largest continuous sand desert; the model answered the Sahara, which
is a larger desert but not a continuous sand body, so the canonical answer is
Rub' al Khali. Both are treated as model errors, not ambiguities, after the
wording revisions; a stricter reading of `hgeo_10` as partially correct would
leave 3 pooled direct-QA failures with any-alternative recovery 3/3 (B 1/3,
C 2/3, D 3/3), with no change in interpretation.

### Paired comparisons

Pooled exploratory analysis (n=200). Difference = first minus second in strict
accuracy (percentage points); 95% CI from 10,000 paired percentile bootstrap
resamples of questions (seed 20261217); p from exact two-sided McNemar test on
discordant pairs; Holm-adjusted across the six comparisons.
Discordant pairs are shown as (first correct, second incorrect) / (first
incorrect, second correct).

| Comparison | Difference (pp) | Bootstrap 95% CI | Discordant | Exact p | Holm p |
| --- | --- | --- | --- | --- | --- |
| A − B | +1.0 | [−1.5, +3.5] | 4 / 2 | 0.688 | 1.000 |
| A − C | +1.0 | [−2.0, +4.0] | 5 / 3 | 0.727 | 1.000 |
| A − D | 0.0 | [−3.0, +3.0] | 4 / 4 | 1.000 | 1.000 |
| B − C | 0.0 | [−3.0, +3.0] | 4 / 4 | 1.000 | 1.000 |
| B − D | −1.0 | [−4.0, +2.0] | 4 / 6 | 0.754 | 1.000 |
| C − D | −1.0 | [−4.0, +2.0] | 4 / 6 | 0.754 | 1.000 |

Per-set paired comparisons show the same picture: no comparison is significant
after Holm correction. For the original set all exact p = 1.0. For the challenge
set exact p values are A−B 1.0, A−C 0.5, A−D 0.5, B−C 0.25, B−D 0.25, C−D 1.0.
For the hard set they are A−B 1.0, A−C 0.219, A−D 1.0, B−C 0.375, B−D 1.0,
C−D 0.508 (all Holm-adjusted p = 1.0). Full per-set tables are in the summary JSON
files.

### Per-domain accuracy (pooled, exploratory)

Each cell is correct out of 50 pooled items per domain.

| Domain | A | B | C | D |
| --- | --- | --- | --- | --- |
| Geography | 46 | 47 | 49 | 50 |
| Science | 50 | 50 | 48 | 48 |
| History | 50 | 49 | 48 | 49 |
| General knowledge | 50 | 48 | 49 | 49 |

All four direct-QA failures were geography items (`cgeo_09`, `cgeo_13`,
`hgeo_10`, `hgeo_18`). With 50 items per cell and only 16 mixed-outcome items
overall, these domain figures are descriptive and noisy.

## Interpretation

**Supported by these runs (for this hosted model and these items):**

- Under deterministic greedy decoding, the model expresses 97–98% of the facts
  correctly in all four formats, with zero `needs_review` outputs. Errors are rare
  and item-specific.
- Formulation-dependent errors exist in both directions. Sixteen of 200 questions
  had a mixed pattern; some failed only under cloze (hard set), some failed only
  under multiple choice (3 hard items), some failed only under paraphrase. No net
  accuracy difference between conditions is detectable: all pairwise differences
  are at most 1 percentage point in the pooled analysis and none survives
  multiplicity correction.
- Direct-QA failure is too rare in this item pool to answer the recovery question
  precisely. Four of 200 direct questions failed, all four were recovered by at
  least one alternative (all four by multiple choice; 3 by cloze; 2 by
  paraphrase), and the recovery confidence interval is wide (51–100%).

**Not supported or not tested:**

- No claim that the model represents or stores any fact parametrically, or that
  recovery reflects latent/internal knowledge.
- No claim that cloze, paraphrase, or multiple choice generally improves
  expression: the pooled accuracy differences are near zero, and multiple choice
  supplies candidate answers and has a 25% guessing baseline.
- No claim about direct-question failure rates beyond these curated sets; the
  sets are non-random and were developed in response to ceiling effects, and
  wording revisions occurred after observing earlier hosted outputs.
- No claim of generalization to other models, datasets, languages, or prompts.

The main methodological finding of the three general-knowledge sets is a ceiling
constraint: a strong 32B model with near-complete recall on standard and long-tail
curated facts leaves too few direct-answer failures (4/200) to power a
within-item recovery study. The Nobel pilot was designed in response. A
direct-only screen selected a domain with 52% screening failure, the evaluation
set excluded every screened item, and the resulting 42 direct failures gave
recovery estimates precise enough to interpret: paraphrase and cloze recovered
few failures (5/42 and 8/42), while four-option multiple choice recovered most
of them (35/42). The next useful step is not another harder free-form item pool
but controls that separate recognition from recall and a second model on the same
frozen items.

## Offline follow-up checks and remaining gaps

Five methodological concerns were recorded while checking the pilot: condition-D
candidate exposure, the selection effect of choosing a hard domain, lack of
human evaluator validation, dataset validity for jointly awarded prizes, and
the ceiling and post-run revisions in the general-knowledge sets. One further
reproducibility gap was that the bootstrap code was not included in the
condensed packet.

Only changes that need no new model calls and no human reviewer were applied in
this revision:

- **Sole-laureate and dataset validity audit.** `experiments/audit_nobel_dataset.py`
  verifies all 96 items against the cached official API record and the final raw
  outputs; 0 checks failed. In particular, 96/96 year-category pairs have exactly
  one laureate entry, so no item is a jointly awarded prize. The audit is
  programmatic, not a human review.
- **Selection-effect framing.** `README.md`, `limitations.md`, and this report now
  state that the Nobel set is a difficulty-enriched slice and that its 43.8%
  direct-failure rate is not an estimate of the model's general failure rate.
- **Code appendix in the condensed packet.** `REVIEW_PACKET_SINGLE.txt` section S9
  reproduces the statistics functions from `src/analysis.py` verbatim and shows
  the command that recomputes the paired tables from the raw-output file.
- **Documentation.** `limitations.md` gained sections 13 (what was not studied)
  and 14 (open methodological items).

Not done, because each would need a new model run, a second annotator, or both:

- Condition-D controls (option reorder, confidence, candidates-shown control, and
  option generation) to separate recognition from recall.
- Independent blind adjudication of the deterministic evaluator and of the item
  pool.
- A representative or prespecified fresh item set, and a second model on the
  frozen 96 items.

## Recommended next steps

1. **Separate option recognition from recall in condition D.** The 35/42
   multiple-choice recoveries show that the four-option format changes expression
   on most direct failures, but not why. Before treating that as evidence about
   knowledge access, add controls that hold option exposure constant: replicate
   each item with reversed or reordered options, ask for a confidence or
   probability over the four options, and compare with a free-generation prompt
   that lists candidate names without marking that exactly one is correct.
2. **Pre-specify stricter free-form scoring and adjudicate it blind.** Six
   correct-scored Nobel outputs named the right laureate alongside an unlisted
   wrong name, and 14 free-form outputs were cut at 32 tokens. A human rater
   labeling a sample (or all) of free-form outputs, blind to condition and
   scoring, should precede any main run so the deterministic evaluator is
   validated rather than assumed.
3. **Independently verify the 96 Nobel items, aliases, and distractors** against
   the official prize records, and expand within-fact variation: multiple
   paraphrases, multiple cloze positions, and reordered option sets per fact, so
   condition effects are not confounded with one surface form per item.
4. **Run at least one differently sized or different-family model on the same
   frozen 96-item set.** A second model with a different direct-failure rate is
   needed to test whether the `IIIC` pattern and the low free-form recovery
   replicate, and whether they scale with capability. A local 0.5B fallback run
   is pipeline history, not a comparable second model.
5. **Keep the screening-to-fresh-set separation in any extension.** Every
   screened fact was excluded from the evaluation set; adding new items should
   preserve that boundary. Do not scale the county-seat pool unless an easier
   stratum is found, because its 95% screening failure rate indicates missing
   knowledge rather than recoverable expression.
6. **Keep the evaluator frozen or versioned.** If scoring rules change, rescore
   all raw outputs, record the version and dataset hash, and report which
   statuses changed, as was done for Nobel v1.0.0 to v1.0.1.

## Reproducibility commands

Final hosted runs (endpoint reachable, key in `~/.informed_pcg_api_key` or
`PILOT_API_KEY`):

```bash
.venv/Scripts/python.exe experiments/run_experiment.py --overwrite
.venv/Scripts/python.exe experiments/run_experiment.py --dataset data/challenge_questions.json --run-name challenge_qwen3_32b --overwrite
.venv/Scripts/python.exe experiments/run_experiment.py --dataset data/hard_questions.json --run-name hard_qwen3_32b --overwrite
.venv/Scripts/python.exe experiments/run_experiment.py --dataset data/nobel_questions.json --run-name nobel_qwen3_32b --overwrite
```

Recompute metrics without model calls:

```bash
.venv/Scripts/python.exe experiments/analyze_results.py --run-name pilot_qwen3_32b
.venv/Scripts/python.exe experiments/analyze_results.py --run-name challenge_qwen3_32b
.venv/Scripts/python.exe experiments/analyze_results.py --run-name hard_qwen3_32b
.venv/Scripts/python.exe experiments/analyze_results.py --run-name nobel_qwen3_32b
```

Rebuild the Nobel evaluation set from the cached official API response (no model
calls; the script refetches the API if the cache file is absent):

```bash
.venv/Scripts/python.exe experiments/build_nobel_dataset.py
```

Run the offline Nobel validity audit (no model calls, no network; writes
`results/dev_screening/nobel_dataset_validity_audit.txt` and exits non-zero on
any failed check):

```bash
.venv/Scripts/python.exe experiments/audit_nobel_dataset.py
```

The direct-only screening runner is `experiments/screen_candidates.py`; the
candidate pools and raw screening outputs are under `results/dev_screening/`.

Rebuild the pooled exploratory analysis:

```bash
.venv/Scripts/python.exe -c "from pathlib import Path; Path('results/raw_outputs/pooled_200_qwen3_32b.jsonl').write_bytes(b''.join(Path(f'results/raw_outputs/{n}.jsonl').read_bytes() for n in ['pilot_qwen3_32b','challenge_qwen3_32b','hard_qwen3_32b']))"
.venv/Scripts/python.exe experiments/analyze_results.py --run-name pooled_200_qwen3_32b
```

Unit tests (49 tests):

```bash
.venv/Scripts/python.exe -m pytest -q
```

Artifacts: raw outputs and manifests in `results/raw_outputs/`, summary JSON and
per-item CSV in `results/metrics/`, four figures per run in `results/figures/`
(the Nobel run writes `nobel_qwen3_32b_*.png`). The historical local-model
validation run lives separately under `results/fallback_local_qwen2_5_0_5b/`,
and screening artifacts plus the archived Nobel v1.0.0 run live under
`results/dev_screening/`.
