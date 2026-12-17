# Limitations

This is a small exploratory behavioral pilot. The limitations below are
consequential for interpretation and have **not** been eliminated.

## 1. Behavioral evidence is not internal-knowledge evidence

The experiment observes only input-output behavior. A correct answer under an
alternative formulation shows that the model *can produce* the correct string
under that prompt in that run. It does not show that the fact is stored
parametrically, where it is represented, whether it is causally used, or whether
the model "knows" the fact in any stronger sense. Conversely, a wrong answer does
not establish that the information is absent from the model's parameters.

Recovery from a direct-question failure is therefore described as **recovery of
expression under a formulation change**, not as proof of hidden or parametric
knowledge.

## 2. Ceiling effect and an underpowered recovery estimate

The hosted 32B model answered 97–98% of the 200 curated facts correctly under
every condition, with zero `needs_review` outputs. Only 4 of 200 questions failed
direct question answering (all four in geography), so the recovery denominator is
4. All four were recovered by at least one alternative (B 2/4, C 3/4, D 4/4), but
the 95% Wilson interval for any-alternative recovery is 51–100%. The original
60-item set had zero direct-QA failures, so recovery is undefined there. The
experiment can show that formulation-dependent errors exist and can go in both
directions on individual items, but it cannot estimate a recovery rate with
useful precision. A study designed to answer the recovery question needs a
prespecified item pool where direct-question failure is common, not rare. The
Nobel pilot in section 12 was built to remove this ceiling and produced a
42-item direct-failure denominator; its own limits are listed below.

## 3. Sequential dataset construction and post-run revisions

The three item sets were not frozen as one benchmark before any hosted model
calls. The original 60-item set was authored first; when it produced a ceiling, a
60-item challenge set was added; when that was also near ceiling (2 direct
failures), an 80-item long-tail hard set was added (2 direct failures). The
pooled 200-item analysis was computed afterward and is exploratory. In addition,
post-run audits led to wording and alias revisions (documented in
`data/README.md`): year-answer cloze statements were changed to "in the year
____", `hgeo_10` was reworded to remove an ambiguity between Nares Strait and
Davis Strait, and `his_02` received adjectival aliases. All sets were rerun after
revision, but the sequence of edits and additions is a design flexibility that
weakens any claim of preregistration.

The Nobel pilot followed the same adaptive pattern. Candidate pools in two
domains were screened direct-only; the county-seat pool failed 38/40 and was
dropped; the Nobel domain failed 25/48 and was selected; the 96 evaluation items
were then drawn fresh while excluding all screened year-category pairs and
laureates. That exclusion protects against screening contamination of the
evaluation facts, but the choice of domain, the decision to proceed with 96 items
(16 per category), and a post-run alias revision (v1.0.0 to v1.0.1) were not
preregistered. The evaluation-set direct failure rate (42/96 = 43.8%) also
differed from the screening rate (25/48 = 52.1%), so screening performance was
only a rough guide to evaluation difficulty.

**The Nobel set is a difficulty-enriched slice, not a representative sample.**
The domain was chosen *because* a direct-only screen found a 52% failure rate on
a related sample of 48 questions. The 43.8% direct-failure rate and the
condition-D recovery rate are therefore conditional on that selection: they
describe this chosen slice of sole-laureate questions and do not estimate how
often the model fails on Nobel facts, or on factual questions in general. A
random sample of Nobel items would almost certainly have a much lower failure
rate and far fewer direct failures to recover from.

## 4. Pretraining data contamination

The model was pretrained on a large web corpus. The facts are curated from widely
documented general knowledge and standard reference works, so they are likely to
appear many times in pretraining data, often in question-answer form. The
experiment cannot separate memorized benchmark-like strings from more general
factual knowledge, and it cannot rule out that particular phrasings or
multiple-choice option sets resemble pretraining artifacts. Contamination is not
measured here.

## 5. Prompt sensitivity and a single surface form per item

Results may depend on the exact system prompt, punctuation, blank token, option
ordering, answer-format instructions, and chat template. Each item has exactly
one condition-B paraphrase and one condition-C cloze statement, so
"paraphrase accuracy" and "cloze accuracy" refer to those specific surface forms,
not to broad task families. Differences between conditions can reflect lexical
choices, blank position, answer length, or syntactic cues rather than a general
task effect. A and B share a system prompt on purpose, but each still has one
selected wording per fact. Greedy decoding gives a single deterministic output
per prompt and cannot distinguish a stable failure from a near-boundary case.

## 6. Unequal task difficulty and multiple-choice guessing

Conditions are not matched for difficulty:

- Multiple-choice recognition exposes the correct answer among four candidates
  and can be solved by elimination or familiarity with the option set. A
  four-option item has a 25% chance-correct rate under uniform random guessing,
  and D accuracy is not chance-corrected. Option order is deterministically
  shuffled, but that does not remove guessing.
- Cloze completion provides local context and constrains answer type and length.
  Even after wording fixes, a cloze measures completion of one sentence, not
  open-ended recall.
- A paraphrase can be easier or harder than the direct question depending on
  lexical frequency and structure.
- Direct questions may invite different answer formats or explanation behavior.

Higher accuracy in one condition is not, by itself, evidence that the underlying
knowledge is represented differently. In the general-knowledge sets the net
differences between A, B, and C were near zero, and in the Nobel set the large
gain is for D alone (A, B, and C do not differ detectably). Multiple-choice
errors also occurred when the correct answer was present among the options
(10 Nobel items and 4 pooled general-knowledge items were correct under A and
wrong under D), so recognition is not uniformly easier at the item level.

## 7. Deterministic free-form evaluation is incomplete

Free-form scoring is deterministic and rule-based, with no model judge and no
human adjudication:

- Correctness requires an accepted answer or alias to appear as a whole phrase in
  normalized output, with no distractor and no local negation of the alias.
  Semantically correct paraphrases that do not contain a listed alias are scored
  incorrect; a valid synonym or spelling missing from `aliases` can cause a false
  negative.
- Local negation detection uses preceding-token cues, contrast resets, "rather
  than"/"instead of", and a few following patterns. It is a heuristic: unusual
  negation scope, multiple clauses, or implicit negation can be misclassified in
  either direction.
- `needs_review` is triggered by alias-plus-distractor or local alias negation; it
  is a screening device, not adjudication. No hosted outputs needed this flag, so
  the host results did not depend on it, but the rule remains unvalidated against
  a human-labeled sample.
- Multiple-choice extraction accepts explicit option letters or exact/unique
  option text; unusual explanations can be flagged rather than parsed.
- An output that names the accepted alias alongside a second, different entity
  who is not one of the item's listed distractors is scored correct. Six such
  outputs occurred in the Nobel run (listed in `REPORT.md`); scoring them as not
  correct would give A 53/96, B 51/96, C 48/96, D 79/96 and would not change the
  main comparison. The rule measures alias presence, not joint correctness.

Manual inspection of the 20 non-correct hosted outputs in the general-knowledge
sets, and of all 42 direct-QA failures and 17 multiple-choice failures in the
Nobel run, found no scoring artifacts. Fourteen free-form Nobel outputs were cut
at the 32-token limit (4 A, 8 B, 2 C); twelve scored incorrect and two scored
correct because the alias appeared before the cut. That audit is not a substitute
for validated annotation.

## 8. Dataset quality and verification

All 200 items in the general-knowledge sets were curated by the author for this
pilot. Each item has a reference pointer, but **no source was fetched and
line-audited, and no independent human auditor reviewed any item**. Distractors
were chosen to be plausible and same-category, but their plausibility was not
normed. Some items may retain subtle ambiguities. In particular, `hgeo_10`'s
model answer "Smith Sound" is arguably a segment of Nares Strait rather than a
different waterway; it is scored incorrect because the question asks for the
strait, and a sensitivity reading that treated it as partially correct would
leave 3 pooled direct failures and 3/3 alternative recovery. The item pool is not
a random sample; it over-represents short, well-sourced, English-language facts
with crisp answers.

The 96 Nobel items were extracted programmatically from the official Nobel Prize
laureates API, which makes the facts more directly sourced than the curated sets.
An offline validity audit (`experiments/audit_nobel_dataset.py`, output
`results/dev_screening/nobel_dataset_validity_audit.txt`, 0 failed checks)
confirmed against the cached API response (`results/dev_screening/
nobel_laureates_raw.json`, 1,028 laureate entries) that every (year, category)
pair has exactly one laureate entry, counting organisations, so no item is a
jointly awarded prize; that each answer equals the official `knownName`; that
every alias follows from the builder's name rules; that all 288 distractors are
other-year same-category API laureates who are not screened; that the prompt
templates match; that no evaluation item overlaps the screening pool; and that
condition D's option order, shuffle seed, correct letter, and prompt match a
recomputation for all 96 items. The audit also confirmed that the five manually
accepted screening name forms contain the official given and family name. These
checks are programmatic comparisons against one cached API record. They are not
an independent human review: they cannot detect an error in the API itself, and
they do not judge whether an alias is a natural way to name the laureate or
whether the generated item wording is good. The item wording and distractor
plausibility were generated by script and were not reviewed by an independent
human auditor. Name forms not generated by the alias rules would be scored
incorrect.

## 9. Statistical limitations

- The hosted per-set samples are 60, 60, and 80 questions; the pooled analysis
  combines 200 items from three differently constructed sets. Confidence
  intervals are wide, especially for the 4 events in the pooled recovery
  estimate. The Nobel set adds 96 items, 16 per category; its recovery estimate
  rests on 42 direct failures, and the per-category cells of 16 are descriptive
  and noisy.
- The Nobel multiple-choice accuracy (79/96) can be compared with a 25% uniform
  guessing baseline (exact one-sided binomial p = 6.9e-32), but guessing is not
  the only alternative to recall; familiarity with the option set and elimination
  are not modeled. Multiple-choice recovery of 35/42 direct failures is a
  behavioral fact about that format, not a corrected estimate of knowledge.
- The 42 direct-QA failures and 6 all-condition failures are point outcomes under
  one greedy decode per prompt; no sampling variance is measured, so a single
  near-boundary response can change a category cell or a discordant-pair count.
- Questions are a curated convenience sample, not a probability sample, so
  p-values from paired tests are descriptive.
- McNemar's exact test assumes paired binary outcomes and exchangeability of
  discordant pairs under the null; it treats questions as independent.
- The paired bootstrap resamples questions and inherits the non-random-sampling
  caveat.
- Six pairwise McNemar tests per analysis are Holm-adjusted, but no correction is
  applied to the many other descriptive summaries (domains, recovery by
  condition, patterns), and no preregistration or power analysis was performed.
- The pooled analysis was computed after seeing per-set results and is
  exploratory; the per-set analyses are the primary record.

## 10. Model and serving limitations

- Only one hosted model is tested. No claim about "language models" in general
  follows.
- The endpoint reports model id `agent-model`; weight identity, revision, fp8
  quantization, and serving details are operator-provided metadata and were not
  independently verified by this repository.
- Serving stack, chat template, and decoding parameters can affect outputs.
- The hosted endpoint is shared and ephemeral; availability and serving state can
  change. The historical local fallback run used a much smaller model and an
  older evaluator and dataset revision, so it is not a comparable second model.
- No sampling variance is measured: each prompt was decoded once greedily.

## 11. Controls are partial

The design holds the model, underlying facts, decode settings, and deterministic
evaluation procedure fixed across conditions, keeps raw outputs, and avoids
answer leakage in free-form prompts (tested for all sets). It does not equalize
task difficulty, control pretraining exposure, vary paraphrases/clozes
systematically, blind the analyst to conditions, or separate recall from option
recognition in condition D. These limitations are not claimed to be resolved.

## 12. Limits specific to the Nobel niche pilot

- **One model.** The 96-item run still uses only the one hosted 32B model; no
  claim about other models or about models in general follows.
- **Condition D is recognition, not free recall.** The strong result of the
  extension is that 35 of 42 direct-QA failures were recovered when the four
  candidate names were shown. The option set exposes the right answer among four
  same-category names, and the design does not reverse or replicate option order,
  measure confidence, or include a candidates-shown-but-no-constraint control.
  The result therefore shows that changing the task from free generation to
  four-option selection changes expression on most failed facts; it is not
  evidence that the model "knew" those facts while failing direct QA, because
  option recognition, familiarity, and elimination are not separated from recall.
- **Coverage.** The set contains sole recipients who are persons, 1901–2020, six
  categories, 16 items each. Shared prizes, organizations, laureates after 2020,
  and other prize domains are excluded, so the direct-failure rate and recovery
  pattern may not generalize to them. The 2020 cutoff was a design choice.
- **Small cells.** Category comparisons (16 items each) and the 6 all-condition
  failures are descriptive; the Economic Sciences reversal (D below A) rests on
  16 items and one direct failure.
- **Single surface form per fact.** As in the general-knowledge sets, each fact
  has one paraphrase and one cloze, so B and C results refer to those wordings
  ("won" vs. "was awarded"; "was awarded to ____").
- **Scoring leniency and truncation.** Six free-form outputs named the accepted
  laureate alongside an unlisted wrong person and were scored correct; 14 outputs
  hit the 32-token limit. Stricter scoring of the six would shift A/B/C down by
  one to three items each without changing the main contrast. The alias list is
  rule-generated and may still miss valid name forms.
- **Non-bitwise reproducibility of greedy decoding.** Between the v1.0.0 and
  v1.0.1 runs, with temperature 0 and the same seed, A/B/C outputs were identical
  but eight D outputs differed in verbosity (letter only vs. letter plus name)
  with unchanged option choices and statuses. Greedy outputs on the shared server
  are therefore not guaranteed to be byte-identical across sessions, although
  task-relevant statuses were stable here.
- **Post-run revision.** The v1.0.0 to v1.0.1 alias change was made after seeing
  outputs and the set was rerun; the archived v1.0.0 files allow the change to be
  audited.
- **Selection effect.** The 43.8% direct-failure rate is not the model's general
  failure rate on Nobel questions; the domain and item pool were chosen to be
  hard (section 3). The recovery percentages have the same denominator and inherit
  the same selection.

## 13. What was not studied

The following were not tested and no claim is made about them:

- A second or larger model, or any model other than the single hosted 32B model.
- Anything about internal representations: no activations, probes, fine-tuning,
  or causal interventions were used.
- Open-ended or multi-sentence factual questions; all items expect one name.
- Shared Nobel prizes, organisations, laureates after 2020, and prize domains
  other than the six categories.
- More than one paraphrase or one cloze wording per fact, and more than one
  sample per prompt (every prompt was decoded once, greedily).
- Multiple-choice controls: option-order reversal, confidence collection, a
  candidates-shown-but-no-selection control, or open-ended option generation.
- Independent, blind human adjudication of correctness or of dataset quality.
- Sample-level variance, calibration, or refusal behavior.

## 14. Open methodological items

Five methodological concerns remain open or only partly addressed. In this
repository revision only checks that need no new model calls and no human
reviewer were applied: the sole-laureate and dataset validity audit above,
selection-effect framing in this file and in `README.md`, and a code appendix
in `REVIEW_PACKET_SINGLE.txt` so the bootstrap and paired tests can be
inspected without reading the repository. The remaining items are recorded as
not done rather than claimed:

- The condition-D candidate-exposure confound needs new model runs (option
  reorder, confidence, candidates-without-constraint control, option generation).
- Independent blind adjudication of scoring needs a second human annotator, not
  available for this revision.
- A representative or prespecified item pool needs a new sampling design and
  new runs.
- A second model needs endpoint access and new runs.
- The author's manual audits of failure outputs remain single-rater.
