"""Build the frozen Nobel-laureate evaluation dataset from the official API.

Development artifact for the niche pilot. Fetches the official Nobel Prize
laureates API (or reuses a cached copy), keeps sole-laureate person prizes,
excludes every year/category pair and every person used in the earlier
direct-only screening pool, samples a balanced fresh set, and writes
data/nobel_questions.json with deterministic distractors and name aliases.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation import normalize_text  # noqa: E402

API = "https://api.nobelprize.org/2.1/laureates"
CACHE = ROOT / "results" / "dev_screening" / "nobel_laureates_raw.json"
SCREEN = ROOT / "results" / "dev_screening" / "nobel_candidates.json"
OUT = ROOT / "data" / "nobel_questions.json"
SEED = 20261217
PER_CATEGORY = 16
MAX_YEAR = 2020

CATEGORIES = {
    "Physics": "physics",
    "Chemistry": "chemistry",
    "Physiology or Medicine": "medicine",
    "Literature": "literature",
    "Peace": "peace",
    "Economic Sciences": "economics",
}


def fetch_laureates() -> list[dict]:
    if CACHE.exists():
        return json.loads(CACHE.read_text(encoding="utf-8"))
    laureates: list[dict] = []
    offset = 0
    while True:
        url = f"{API}?limit=200&offset={offset}"
        request = urllib.request.Request(url, headers={"User-Agent": "research-pilot/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = json.loads(response.read().decode("utf-8"))
        laureates.extend(payload["laureates"])
        offset += 200
        if offset >= payload["meta"]["count"]:
            break
        time.sleep(0.5)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(laureates, ensure_ascii=False), encoding="utf-8")
    return laureates


PARTICLES = {
    "van", "von", "de", "del", "der", "den", "di", "da", "du", "la", "le",
    "bin", "ibn", "al", "el", "ter", "ten", "zu", "zur",
}
EXTRA_ALIASES = {
    "Abiy Ahmed Ali": ["Abiy Ahmed"],
}
HONORIFIC_RE = re.compile(
    r"^(?:sir|lord|lady|dame|dr|prof|professor|rev|reverend|baron|baroness|viscount|count|countess)\.?\s+(.+)$",
    flags=re.IGNORECASE,
)


def name_variants(known: str, full: str, given: str, family: str) -> list[str]:
    base = [known, full]
    if given and family:
        base.append(f"{given} {family}")
        honorific_stripped = HONORIFIC_RE.sub("", given).strip()
        if honorific_stripped:
            base.append(f"{honorific_stripped} {family}")
            base.append(f"{honorific_stripped.split()[0]} {family}")

    expanded: set[str] = set()
    queue = [" ".join(value.split()) for value in base if value and value.strip()]
    while queue:
        value = queue.pop()
        if not value or value in expanded:
            continue
        expanded.add(value)
        candidates: set[str] = set()

        for match in re.finditer(r"\(([^)]+)\)", value):
            inner = match.group(1).strip()
            if inner:
                candidates.add(inner)
        if "(" in value:
            stripped = " ".join(re.sub(r"\([^)]*\)", " ", value).split())
            if stripped:
                candidates.add(stripped)
            merged = " ".join(
                re.sub(r"\(([^)]*)\)", lambda m: " " + m.group(1).strip() + " ", value).split()
            )
            if merged:
                candidates.add(merged)
        honorific = HONORIFIC_RE.match(value)
        if honorific:
            candidates.add(honorific.group(1).strip())
        ordinal = re.match(r"^(?:the\s+)?\d+(?:st|nd|rd|th)\s+(.+)$", value, flags=re.IGNORECASE)
        if ordinal:
            candidates.add(ordinal.group(1).strip())
        suffix_stripped = re.sub(
            r",?\s+(?:Jr\.?|Sr\.?|III|II|IV)\s*$", "", value, flags=re.IGNORECASE
        ).strip()
        if suffix_stripped and suffix_stripped != value:
            candidates.add(suffix_stripped)
        tokens = value.split()
        if len(tokens) > 2:
            kept = [
                token
                for index, token in enumerate(tokens)
                if index == 0 or not re.fullmatch(r"[A-Za-z]\.", token)
            ]
            if len(kept) >= 2 and kept != tokens:
                candidates.add(" ".join(kept))

        parts = value.split()
        if len(parts) >= 3:
            middle = parts[1:-1]
            if all(
                re.fullmatch(r"[A-Z][a-z]+", token) and token.lower() not in PARTICLES
                for token in middle
            ):
                initials = " ".join(token[0] + "." for token in middle)
                candidates.add(f"{parts[0]} {initials} {parts[-1]}")

        spaced = re.sub(r"\b([A-Z])\.(?=[A-Z]\.)", lambda m: m.group(1) + ". ", value)
        if spaced != value:
            candidates.add(spaced)
        compact = re.sub(r"(?<![A-Za-z])([A-Z])\.\s+(?=[A-Z]\.)", lambda m: m.group(1) + ".", value)
        if compact != value:
            candidates.add(compact)

        for candidate in candidates:
            candidate = " ".join(candidate.split())
            if not candidate or candidate in expanded:
                continue
            if len(candidate.split()) == 1 and len(value.split()) > 1:
                continue  # avoid bare surname or bare title aliases
            if candidate.endswith("."):
                continue  # avoid truncated inner-initial fragments
            queue.append(candidate)

    for extra in EXTRA_ALIASES.get(known, []):
        expanded.add(extra)

    original_tokens = {normalize_text(value) for value in base}
    ordered = sorted(expanded, key=lambda value: (normalize_text(value) not in original_tokens, value))
    return ordered


def sample_seed(label: str) -> int:
    material = f"{SEED}:nobel:{label}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big")


def main() -> int:
    laureates = fetch_laureates()
    screened = json.loads(SCREEN.read_text(encoding="utf-8"))
    screened_keys = set()
    screened_names = set()
    for item in screened:
        screened_keys.add((str(item["meta"]["year"]), item["meta"]["category"]))
        screened_names.add(normalize_text(item["answer"]))

    # Count all laureate entries per (year, category) to detect shared prizes.
    entries_by_prize: dict[tuple[str, str], int] = {}
    for laureate in laureates:
        for prize in laureate.get("nobelPrizes", []):
            key = (prize["awardYear"], prize["category"]["en"])
            entries_by_prize[key] = entries_by_prize.get(key, 0) + 1

    eligible: list[dict] = []
    persons_by_category: dict[str, list[dict]] = {}
    for laureate in laureates:
        if "knownName" not in laureate or "gender" not in laureate:
            continue  # organizations
        known = laureate["knownName"]["en"]
        full = (laureate.get("fullName") or {}).get("en") or known
        given = (laureate.get("givenName") or {}).get("en") or ""
        family = (laureate.get("familyName") or {}).get("en") or ""
        for prize in laureate.get("nobelPrizes", []):
            year = str(prize["awardYear"])
            category = prize["category"]["en"]
            if category not in CATEGORIES:
                continue
            if prize.get("prizeStatus") != "received":
                continue
            if not year.isdigit() or int(year) > MAX_YEAR:
                continue
            variants = name_variants(known, full, given, family)
            entry = {
                "laureate_id": str(laureate["id"]),
                "year": int(year),
                "category": category,
                "domain": CATEGORIES[category],
                "known": known,
                "full": full,
                "variants": variants,
                "family_norm": normalize_text(family),
            }
            persons_by_category.setdefault(category, []).append(entry)
            if str(prize.get("portion")) != "1":
                continue
            if entries_by_prize.get((year, category), 0) != 1:
                continue
            if (year, category) in screened_keys:
                continue
            if normalize_text(known) in screened_names or normalize_text(full) in screened_names:
                continue
            eligible.append(entry)
    for entries in persons_by_category.values():
        entries.sort(key=lambda entry: (entry["year"], entry["known"]))

    by_category: dict[str, list[dict]] = {}
    for entry in eligible:
        by_category.setdefault(entry["category"], []).append(entry)
    for entries in by_category.values():
        entries.sort(key=lambda entry: (entry["year"], entry["known"]))

    rng = random.Random(SEED)
    selected: list[dict] = []
    print("pool sizes:", {cat: len(by_category.get(cat, [])) for cat in CATEGORIES})
    for category in CATEGORIES:
        pool = by_category.get(category, [])
        if len(pool) < PER_CATEGORY:
            raise SystemExit(f"Not enough eligible entries for {category}: {len(pool)}")
        selected.extend(rng.sample(pool, PER_CATEGORY))
    rng.shuffle(selected)

    questions: list[dict] = []
    for index, entry in enumerate(selected, start=1):
        qid = f"nl_{index:03d}"
        category = entry["category"]
        year = entry["year"]
        answer = entry["known"]
        accepted_keys = {normalize_text(value) for value in entry["variants"]}
        answer_surname = entry["family_norm"]

        same_category = [
            other
            for other in persons_by_category[category]
            if other["laureate_id"] != entry["laureate_id"]
            and other["year"] != year
            and other["family_norm"] != answer_surname
            and normalize_text(other["known"]) not in accepted_keys
            and normalize_text(other["known"]) not in screened_names
        ]
        distractor_rng = random.Random(sample_seed(f"distractors:{qid}"))
        distractors: list[str] = []
        seen_names = {normalize_text(answer)}
        for other in distractor_rng.sample(same_category, min(len(same_category), 40)):
            key = normalize_text(other["known"])
            if key in seen_names:
                continue
            distractors.append(other["known"])
            seen_names.add(key)
            if len(distractors) == 3:
                break
        if len(distractors) != 3:
            raise SystemExit(f"Could not find three distractors for {qid}")

        aliases = []
        seen_alias_keys = {normalize_text(answer)}
        for value in entry["variants"]:
            key = normalize_text(value)
            if value != answer and key not in seen_alias_keys:
                aliases.append(value)
                seen_alias_keys.add(key)
        questions.append(
            {
                "id": qid,
                "domain": entry["domain"],
                "direct_question": f"Who won the Nobel Prize in {category} in {year}?",
                "paraphrase_question": f"Who was awarded the Nobel Prize in {category} in {year}?",
                "cloze_statement": (
                    f"The Nobel Prize in {category} in {year} was awarded to ____."
                ),
                "answer": answer,
                "aliases": aliases,
                "distractors": distractors,
                "source": (
                    "Nobel Prize official laureates API, https://api.nobelprize.org/2.1/laureates "
                    f"(laureate id {entry['laureate_id']}, {year} {category}); accessed 2026-12-17"
                ),
            }
        )

    payload = {
        "dataset_version": "1.0.1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "domains": list(CATEGORIES.values()),
        "description": (
            "Niche-domain pilot dataset: sole recipients of the Nobel Prize and the "
            "Sveriges Riksbank Prize in Economic Sciences in Memory of Alfred Nobel "
            "(asked as 'Nobel Prize in Economic Sciences'), 1901-2020. Six prize "
            "categories, 16 items each, 96 items total."
        ),
        "curation_note": (
            "Built programmatically from the official Nobel Prize laureates API. Only "
            "year-category pairs with a single person laureate and portion '1' are used. "
            "Year-category pairs and persons in the earlier 48-item direct-only screening "
            "pool (results/dev_screening/nobel_candidates.json) are excluded, so these "
            "items were never screened on the model before the frozen four-condition run. "
            "Aliases are deterministic name variants: Nobel API known name, full name, "
            "given name plus family name, and first given name plus family name. "
            "Distractors are three other sole laureates from the same category, sampled "
            "deterministically and never sharing the answer surname. Paraphrase swaps "
            "'won' for 'was awarded'; cloze blanks the laureate name. Version 1.0.1 "
            "adds middle-initial alias forms (for example 'Hans A. Bethe') and the "
            "curated alias 'Abiy Ahmed' for Abiy Ahmed Ali, after the first v1.0.0 "
            "run audit found these correct output forms were not being matched."
        ),
        "verification_statement": (
            "Answers, names, and prize years come from the official Nobel Prize laureates "
            "API (api.nobelprize.org) and were checked programmatically for sole-laureate "
            "status. No independent human auditor reviewed the items, and the dataset is "
            "not independently verified beyond the API record."
        ),
        "questions": questions,
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    counts: dict[str, int] = {}
    for question in questions:
        counts[question["domain"]] = counts.get(question["domain"], 0) + 1
    print("wrote", OUT, len(questions), counts)
    for question in questions[:6]:
        line = f"{question['id']} {question['direct_question']} -> {question['answer']} | {question['aliases']} | {question['distractors']}"
        print(line.encode("ascii", "backslashreplace").decode("ascii"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
