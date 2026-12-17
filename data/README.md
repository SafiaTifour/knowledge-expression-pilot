# Datasets

This directory contains four datasets for the four-condition knowledge-expression
pilot: three curated general-knowledge QA sets and one programmatically built
Nobel-laureate set from the niche-domain pilot. They are kept separate from the
model and analysis code so items can be inspected or extended without touching
the pipeline.

| File | Items | Per domain | Version | SHA-256 |
| --- | --- | --- | --- | --- |
| `questions.json` | 60 | 15 | 1.2.0 | `f690c32fa9da975fd15d7121d95f3a7a6fb9756492ecc914a1a8a0ab208b557e` |
| `challenge_questions.json` | 60 | 15 | 1.1.0 | `6d3a4229ca7c866151221733912f3ee51eadf7f82bed0b7ceefe815e1f137aa4` |
| `hard_questions.json` | 80 | 20 | 1.2.0 | `855aa7045adca86e2c400a83bb5d8888bfad93b517205c547640cb2a2b434e80` |
| `nobel_questions.json` | 96 | 16 | 1.0.1 | `4185930504ae242a9beed43f9cce8185820c1d5421057024448791b556c959f9` |

The general-knowledge sets use the domains geography, science, history, and
general knowledge. The Nobel set uses six prize categories: physics, chemistry,
medicine (Physiology or Medicine), literature, peace, and economics (Economic
Sciences). Each dataset declares its allowed domains in a top-level `domains`
list, which the loader validates against. The original set was authored first;
the challenge and hard sets were added because the hosted model was near ceiling
on earlier sets. The Nobel set was built after a direct-only screening run on the
hosted model: 48 Nobel-laureate candidates were screened with the condition-A
prompt, and the 96 Nobel items were drawn fresh while excluding every screened
year-category pair and every screened laureate. All sets share the same schema
and task mapping:

| Condition | Field used | Task |
| --- | --- | --- |
| A | `direct_question` | Direct question answering |
| B | `paraphrase_question` | Semantically equivalent paraphrased question |
| C | `cloze_statement` | Cloze completion with one `____` blank |
| D | `direct_question` + options | Four-option multiple-choice recognition |

## Composition and schema

Each object in `questions` has:

| Field | Type | Meaning |
| --- | --- | --- |
| `id` | string | Unique question id (`geo_01`, `cgeo_01`, `hgeo_01`, `nl_001`, ...) |
| `domain` | string | One of the dataset's declared domains (see top-level `domains`) |
| `direct_question` | string | Condition A wording; also the stem for condition D |
| `paraphrase_question` | string | Condition B wording |
| `cloze_statement` | string | Condition C wording with exactly one `____` blank |
| `answer` | string | Canonical answer, also the correct multiple-choice option |
| `aliases` | list of strings | Additional acceptable surface forms; the canonical answer is always accepted |
| `distractors` | list of 3 strings | Plausible, same-category wrong options used only in condition D |
| `source` | string | Standard reference where the fact can be checked |

Multiple-choice options are not stored. At run time condition D builds the four
options from `answer` plus `distractors` and shuffles them with a deterministic
per-question seed derived from `sha256(seed:condition:question_id)`. The resulting
option order and correct index are recorded in every raw output and per-item CSV.

## Verification status

Every file carries an explicit `verification_statement`:

> Facts were curated from widely documented general knowledge and standard
> reference works. Each item names a standard reference where the fact can be
> checked. No source was fetched or line-audited during this pilot, and no
> independent human auditor reviewed the items. Treat the dataset as
> author-curated, not independently verified.

The `source` strings are pointers for later checking, not a claim of line-level
verification. Any extension into a formal study should include independent
verification of each item, alias, distractor, and cloze blank.

The Nobel file has its own verification statement: answers, names, and prize
years were extracted programmatically from the official Nobel Prize laureates API
(`https://api.nobelprize.org/2.1/laureates`, cached at
`results/dev_screening/nobel_laureates_raw.json`, accessed 2026-12-17) and
checked for sole-laureate status, but no independent human auditor reviewed the
items. The sole-laureate check is an offline audit script,
`experiments/audit_nobel_dataset.py`, which writes
`results/dev_screening/nobel_dataset_validity_audit.txt`; it passed with 0
failed checks. It confirms that all 96 year-category pairs have exactly one
laureate entry in the cached API record (persons and organisations both
counted, so no item is a jointly awarded prize), that each answer equals the API
known name, that each alias list equals the builder's rule output, that all 288
distractors satisfy the same-category, other-year, different-surname rules, that
the prompt templates match, that no evaluation item overlaps the screening pool,
and that condition D's option order, seed, and correct letter match a
recomputation. The check compares against the cached API record and the
documented rules; it is not a human review and does not verify anything beyond
what that API record states. The file is generated by
`experiments/build_nobel_dataset.py` (seed 20261217, deterministic sampling,
aliases, and distractors). Only person laureates who received the prize as sole
recipient (portion `"1"`) of that year-category in 1901–2020 are eligible.
Names come from the API's known-name and full-name fields. Aliases are
deterministic name variants (honorific and suffix removal,
particle-preserving short forms, middle-initial variants) plus the curated form
"Abiy Ahmed" for `nl_012`.

## Curation rules

- Prefer facts with one standard answer in standard reference works.
- Avoid contested definitions, changing answers, and ambiguous wording.
- Keep the same underlying fact across A, B, C, and D.
- Write paraphrases that do not add or remove constraints.
- Put one blank at the answer position and make the expected answer type explicit
  (for example "in the year ____" for year answers, so a place cannot fill the
  blank).
- Use plausible same-category distractors.
- Do not include an accepted answer or distractor in a free-form prompt.

## Answer normalization and evaluation

Evaluation is deterministic (`src/evaluation.py`). Text is normalized with NFKD
and diacritics removed, lowercased, `&` -> `and`, dotted initialisms collapsed
(`U.S.` -> `us`), punctuation converted to spaces except decimal points between
digits, numeric tokens canonicalized (`7.0` -> `7`), whitespace collapsed, and a
single leading article removed when other tokens remain.

An output is correct when the normalized text contains the canonical answer or an
accepted alias, contains no distractor for the item, and does not locally negate
the alias. An alias plus a distractor, or a negated alias, is flagged
`needs_review`. An output with no alias is `incorrect`.

## Extending or checking the data

1. Add new objects with unique ids and all schema fields.
2. Keep exactly three distractors and exactly one `____` in each cloze statement;
   make sure the blank's expected answer type is explicit.
3. Run the tests:

```bash
.venv/Scripts/python.exe -m pytest tests/test_dataset.py tests/test_prompts.py tests/test_challenge_dataset.py tests/test_nobel_dataset.py -q
```

4. Run a dry run to inspect prompts and option construction:

```bash
.venv/Scripts/python.exe experiments/run_experiment.py --dry-run --dataset data/hard_questions.json
```

To rebuild the Nobel set from the cached API response (no model calls):

```bash
.venv/Scripts/python.exe experiments/build_nobel_dataset.py
```

To run the offline Nobel validity audit (no model calls, no network):

```bash
.venv/Scripts/python.exe experiments/audit_nobel_dataset.py
```
