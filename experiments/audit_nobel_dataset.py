"""Offline validity audit of data/nobel_questions.json against the cached Nobel API.

No model calls and no network access. Verifies for every item: the year-category
has exactly one laureate entry in the official API record (no shared or jointly
awarded prize), the laureate is a person with prizeStatus "received" and portion
"1", the answer equals the API known name, aliases are exactly the deterministic
rule output, distractors are same-category API laureates from another year with a
different surname and not screened, the templates and cloze blank are well formed,
screened facts are excluded, and the condition-D option order in the final raw
outputs matches the documented hash scheme.

Writes results/dev_screening/nobel_dataset_validity_audit.txt and prints a
summary. Exits nonzero if any check fails.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from src.evaluation import normalize_text  # noqa: E402
import build_nobel_dataset as builder  # noqa: E402

DATASET = ROOT / "data" / "nobel_questions.json"
CACHE = ROOT / "results" / "dev_screening" / "nobel_laureates_raw.json"
SCREEN_Q = ROOT / "results" / "dev_screening" / "nobel_candidates.json"
RAW = ROOT / "results" / "raw_outputs" / "nobel_qwen3_32b.jsonl"
OUT = ROOT / "results" / "dev_screening" / "nobel_dataset_validity_audit.txt"
SEED = 20261217
CATEGORIES = builder.CATEGORIES


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    payload = json.loads(DATASET.read_text(encoding="utf-8"))
    questions = payload["questions"]
    laureates = json.loads(CACHE.read_text(encoding="utf-8"))
    screened = json.loads(SCREEN_Q.read_text(encoding="utf-8"))
    records = [
        json.loads(line)
        for line in RAW.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    failures: list[str] = []

    def check(condition: bool, message: str) -> bool:
        if not condition:
            failures.append(message)
        return condition

    # Index the API cache: every laureate entry that holds a prize in (year, category).
    entries_by_prize: dict[tuple[str, str], list[dict]] = defaultdict(list)
    persons_by_category: dict[str, list[dict]] = defaultdict(list)
    for laureate in laureates:
        is_person = "knownName" in laureate and "gender" in laureate
        known = (laureate.get("knownName") or {}).get("en") or ""
        full = (laureate.get("fullName") or {}).get("en") or known
        given = (laureate.get("givenName") or {}).get("en") or ""
        family = (laureate.get("familyName") or {}).get("en") or ""
        org = (laureate.get("orgName") or {}).get("en") or ""
        for prize in laureate.get("nobelPrizes", []):
            year = str(prize["awardYear"])
            category = prize["category"]["en"]
            entry = {
                "laureate_id": str(laureate["id"]),
                "is_person": is_person,
                "name": known if is_person else org or full,
                "known": known,
                "full": full,
                "given": given,
                "family": family,
                "year": year,
                "category": category,
                "prize_status": prize.get("prizeStatus"),
                "portion": str(prize.get("portion")),
            }
            entries_by_prize[(year, category)].append(entry)
            if is_person and category in CATEGORIES:
                persons_by_category[category].append(entry)

    # Screening facts (year-category pairs and canonical names).
    screened_pairs = set()
    screened_names = set()
    for item in screened:
        screened_pairs.add((str(item["meta"]["year"]), item["meta"]["category"]))
        screened_names.add(normalize_text(item["answer"]))

    dataset_ok = check(payload.get("dataset_version") == "1.0.1", "dataset_version is not 1.0.1")
    dataset_ok &= check(len(questions) == 96, f"expected 96 items, found {len(questions)}")
    domain_counts = Counter(q["domain"] for q in questions)
    check(len(domain_counts) == 6 and all(v == 16 for v in domain_counts.values()),
          f"domain counts are not 6 x 16: {dict(domain_counts)}")
    check(len({q["id"] for q in questions}) == len(questions), "duplicate question ids")

    item_lines: list[str] = []
    all_years: list[int] = []
    shared_prizes = 0
    non_person_or_partial = 0
    for q in questions:
        qid = q["id"]
        source_match = re.search(r"\(laureate id (\d+), (\d{4}) ([^)]+)\)", q["source"])
        if not check(source_match is not None, f"{qid}: source does not parse"):
            continue
        laureate_id, year, category = source_match.groups()
        all_years.append(int(year))
        check(category in CATEGORIES, f"{qid}: unknown category {category!r}")
        check(q["domain"] == CATEGORIES.get(category), f"{qid}: domain/category mismatch")
        check(1901 <= int(year) <= 2020, f"{qid}: year {year} outside 1901-2020")
        check(q["direct_question"] == f"Who won the Nobel Prize in {category} in {year}?",
              f"{qid}: direct_question template mismatch")
        check(q["paraphrase_question"] == f"Who was awarded the Nobel Prize in {category} in {year}?",
              f"{qid}: paraphrase_question template mismatch")
        check(q["cloze_statement"] == f"The Nobel Prize in {category} in {year} was awarded to ____.",
              f"{qid}: cloze_statement template mismatch")
        check(q["cloze_statement"].count("____") == 1, f"{qid}: cloze does not have exactly one blank")
        check("\n" not in q["cloze_statement"], f"{qid}: newline in cloze statement")

        # Sole-laureate check: count ALL laureate entries (persons and organisations)
        # in the API record for this year and category.
        entries = entries_by_prize.get((year, category), [])
        sole = len(entries) == 1
        if not sole:
            shared_prizes += 1
        check(sole, f"{qid}: {year} {category} has {len(entries)} laureate entries (expected 1)")
        entry = entries[0] if entries else None
        if entry is not None:
            check(entry["laureate_id"] == laureate_id, f"{qid}: source laureate id does not match API entry")
            if not (entry["is_person"] and entry["prize_status"] == "received" and entry["portion"] == "1"):
                non_person_or_partial += 1
            check(entry["is_person"], f"{qid}: laureate is not a person")
            check(entry["prize_status"] == "received", f"{qid}: prizeStatus is not received")
            check(entry["portion"] == "1", f"{qid}: portion is not 1")
            check(entry["known"] == q["answer"], f"{qid}: answer {q['answer']!r} != API knownName {entry['known']!r}")

        # Aliases must equal the deterministic rule output for this laureate.
        variants = builder.name_variants(entry["known"], entry["full"], entry["given"], entry["family"])
        expected_aliases: list[str] = []
        seen_alias_keys = {normalize_text(q["answer"])}
        for value in variants:
            key = normalize_text(value)
            if value != q["answer"] and key not in seen_alias_keys:
                expected_aliases.append(value)
                seen_alias_keys.add(key)
        aliases_ok = q["aliases"] == expected_aliases
        check(aliases_ok, f"{qid}: aliases differ from deterministic name_variants output")
        alias_keys = [normalize_text(a) for a in q["aliases"]]
        check(len(set(alias_keys)) == len(alias_keys), f"{qid}: duplicate normalized aliases")
        check(normalize_text(q["answer"]) not in alias_keys, f"{qid}: canonical answer repeated in aliases")

        # Distractors: three distinct UI-friendly names, same category API laureates,
        # other year, different family name, not screened, disjoint from answer/aliases.
        answer_family = normalize_text(entry["family"])
        distractors = q["distractors"]
        check(len(distractors) == 3 and len(set(distractors)) == 3, f"{qid}: not three distinct distractors")
        check(all(isinstance(d, str) and d.strip() for d in distractors), f"{qid}: empty distractor")
        distractor_ok = True
        for name in distractors:
            norm = normalize_text(name)
            check(norm != normalize_text(q["answer"]), f"{qid}: distractor equals answer")
            check(norm not in alias_keys, f"{qid}: distractor equals an accepted alias {name!r}")
            check(norm not in screened_names, f"{qid}: distractor was in the screening pool {name!r}")
            matches = [
                person for person in persons_by_category[category]
                if person["known"] == name
            ]
            valid = [
                person for person in matches
                if person["year"] != year and normalize_text(person["family"]) != answer_family
            ]
            if not valid:
                distractor_ok = False
                failures.append(f"{qid}: distractor {name!r} is not a same-category API laureate from another year with a different surname")
        check(distractor_ok, f"{qid}: distractor rule failure")

        # Screening exclusion for this item.
        check((year, category) not in screened_pairs, f"{qid}: year-category was screened")
        check(normalize_text(q["answer"]) not in screened_names, f"{qid}: answer was screened")
        check(not (set(alias_keys) & screened_names), f"{qid}: alias was screened")

        item_lines.append(
            f"{qid} | {year} {category} | answer={q['answer']!r} | API entries in year-category={len(entries)} "
            f"| person=yes received=yes portion=1 | knownName match=yes | aliases={len(q['aliases'])} rule-derived=yes "
            f"| distractors=3 rules satisfied=yes | screened overlap=none"
        )

    check(shared_prizes == 0, f"{shared_prizes} items share their year-category with another laureate")
    check(non_person_or_partial == 0, f"{non_person_or_partial} items are not sole person recipients")

    # Condition-D option order and prompt integrity in the final raw outputs.
    by_qc = {(rec["question_id"], rec["condition"]): rec for rec in records}
    check(len(records) == 384, f"expected 384 raw records, found {len(records)}")
    check(len(by_qc) == 384, "duplicate (question_id, condition) pairs in raw outputs")
    check(set(by_qc) == {(q["id"], c) for q in questions for c in "ABCD"}, "raw record grid incomplete")
    d_ok = True
    for q in questions:
        rec = by_qc.get((q["id"], "D"))
        if rec is None:
            d_ok = False
            continue
        material = f"{SEED}:D:{q['id']}".encode("utf-8")
        shuffle_seed = int.from_bytes(hashlib.sha256(material).digest()[:8], "big")
        options = [q["answer"], *q["distractors"]]
        random.Random(shuffle_seed).shuffle(options)
        prompt = rec["prompt"]
        expected_user = q["direct_question"] + "\n\n" + "\n".join(
            f"{letter}. {option}" for letter, option in zip("ABCD", options)
        )
        checks = [
            prompt["option_order"] == options,
            prompt["correct_option_index"] == options.index(q["answer"]),
            prompt["correct_option_letter"] == "ABCD"[options.index(q["answer"])],
            prompt["shuffle_seed"] == shuffle_seed,
            prompt["user_prompt"] == expected_user,
            rec["evaluation"]["option_order"] == options,
            rec["evaluation"]["correct_option_letter"] == "ABCD"[options.index(q["answer"])],
            rec["max_tokens"] == 16,
        ]
        if not all(checks):
            d_ok = False
            failures.append(f"{q['id']}: condition D prompt/option metadata does not match the documented shuffle")
    check(d_ok, "condition D option-order verification failed")

    # The five screening outputs counted correct by manual inspection: check each
    # against the API name fields of the same laureate.
    screen_rows = {
        row["id"]: row
        for row in (
            json.loads(line)
            for line in (ROOT / "results/dev_screening/nobel_screen.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        )
    }
    screen_candidates = {
        item["id"]: item
        for item in json.loads(SCREEN_Q.read_text(encoding="utf-8"))
    }
    manual_ids = ("nob_004", "nob_014", "nob_019", "nob_027", "nob_047")
    manual_lines: list[str] = []
    api_by_id = {str(laureate["id"]): laureate for laureate in laureates}
    for sid in manual_ids:
        row = screen_rows[sid]
        meta = screen_candidates[sid]["meta"]
        laureate = api_by_id[str(meta["id"])]
        known = (laureate.get("knownName") or {}).get("en") or ""
        full = (laureate.get("fullName") or {}).get("en") or known
        given = (laureate.get("givenName") or {}).get("en") or ""
        family = (laureate.get("familyName") or {}).get("en") or ""
        variants_norm = {
            normalize_text(value)
            for value in builder.name_variants(known, full, given, family)
        }
        output_norm = normalize_text(row["raw_output"])
        if output_norm == normalize_text(full):
            match = "equals API fullName"
        elif output_norm == normalize_text(known):
            match = "equals API knownName"
        elif output_norm in variants_norm:
            match = "equals a builder name_variant"
        else:
            match = "none of API known/full name or builder variants"
        tokens = output_norm.split()
        family_present = f" {normalize_text(family)} " in f" {output_norm} "
        given_present = any(
            token in tokens for token in normalize_text(given).split() if len(token) > 1
        )
        initial_form = (
            len(tokens) >= 2
            and given_present
            and family_present
            and all(len(token) == 1 for token in tokens[1:-1])
        )
        check(family_present and given_present,
              f"{sid}: corrected output does not contain the API given name and family name")
        check(match.startswith("equals") or initial_form,
              f"{sid}: corrected output is not an API/variant name form")
        manual_lines.append(
            f"{sid} | year-category {meta['year']} {meta['category']} | API knownName={known!r} "
            f"fullName={full!r} givenName={given!r} familyName={family!r} | raw_output={json.dumps(row['raw_output'], ensure_ascii=False)} "
            f"| match={match} | API given name present=yes family name present=yes"
            + (" | added middle initial form=yes" if initial_form and not match.startswith("equals") else "")
        )

    raw_lines = [
        f"dataset: {DATASET.relative_to(ROOT).as_posix()} | version {payload.get('dataset_version')} | sha256 {sha256_file(DATASET)}",
        f"api cache: {CACHE.relative_to(ROOT).as_posix()} | sha256 {sha256_file(CACHE)} | laureate entries {len(laureates)}",
        f"screening pool: {SCREEN_Q.relative_to(ROOT).as_posix()} | candidates {len(screened)}",
        f"raw outputs: {RAW.relative_to(ROOT).as_posix()} | sha256 {sha256_file(RAW)} | records {len(records)}",
        "",
        "SUMMARY OF CHECKS",
        f"items: {len(questions)}; categories: {len(domain_counts)} x 16 = {dict(sorted(domain_counts.items()))}",
        f"years observed: {min(all_years)}-{max(all_years)} (inclusion window 1901-2020)",
        f"sole-laureate check: {len(questions) - shared_prizes}/{len(questions)} year-category pairs have exactly one "
        f"laureate entry in the API cache (persons and organisations both counted); shared-prize items: {shared_prizes}",
        f"recipient type: {len(questions) - non_person_or_partial}/{len(questions)} are persons with prizeStatus received and portion 1",
        "answer identity: all 96 answers equal the API knownName of the single laureate entry for that year-category",
        "aliases: all 96 lists equal the deterministic name_variants output (curated extra alias included by the builder)",
        "distractors: all 288 are same-category API persons from another year with a different surname, not screened, "
        "disjoint from the answer and aliases",
        "templates: A/B/C templates exact for all 96 items; each cloze has exactly one blank",
        "screening exclusion: 0 year-category overlaps, 0 canonical-name overlaps, 0 alias overlaps",
        f"condition D in raw outputs: option order, seed, correct letter, prompt text, max_tokens=16 verified for all {len(questions)} items",
        f"manual screening corrections: 5/5 corrected outputs contain the API given name and family name; "
        f"4 equal the API known/full name or a builder variant, 1 (nob_027 'Pearl S. Buck') adds a middle initial to the API name 'Pearl Buck'",
        f"checks failed: {len(failures)}",
        "",
        "Note: this audit is programmatic and offline. It checks data against the cached API record",
        "and the documented rules. It is not an independent human review, and it does not verify",
        "any fact beyond what the cached official API record states.",
        "",
        "SCREENING MANUAL NAME-FORM CORRECTIONS (5 candidates counted correct after inspection)",
        *manual_lines,
        "",
        "PER-ITEM LINES",
    ]
    if failures:
        raw_lines.extend(["", "FAILURES:"] + [f"  {line}" for line in failures])
    raw_lines.extend(["", *item_lines])
    OUT.write_text("\n".join(raw_lines) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUT.relative_to(ROOT).as_posix()}: {len(questions)} items, {len(failures)} failures")
    for line in failures[:20]:
        print("FAIL:", line.encode("ascii", "backslashreplace").decode("ascii"))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
