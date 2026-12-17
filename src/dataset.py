"""Dataset loading, schema definitions, and validation."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

DOMAINS = ("geography", "science", "history", "general_knowledge")
CONDITIONS = ("A", "B", "C", "D")
CLOZE_BLANK = "____"


class DatasetError(ValueError):
    """Raised when the factual QA dataset violates the expected schema."""


@dataclass(frozen=True)
class Question:
    id: str
    domain: str
    direct_question: str
    paraphrase_question: str
    cloze_statement: str
    answer: str
    aliases: tuple[str, ...]
    distractors: tuple[str, ...]
    source: str

    def accepted_answers(self) -> list[str]:
        """Return the canonical answer followed by unique aliases."""
        ordered: list[str] = []
        for value in (self.answer, *self.aliases):
            if value not in ordered:
                ordered.append(value)
        return ordered


@dataclass(frozen=True)
class Dataset:
    path: Path
    version: str
    created_utc: str
    description: str
    curation_note: str
    verification_statement: str
    questions: tuple[Question, ...]
    domains: tuple[str, ...] = DOMAINS

    def by_id(self) -> dict[str, Question]:
        return {question.id: question for question in self.questions}

    def domain_counts(self) -> dict[str, int]:
        counts = {domain: 0 for domain in self.domains}
        for question in self.questions:
            counts[question.domain] = counts.get(question.domain, 0) + 1
        return counts


def _validation_key(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    normalized = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    normalized = re.sub(r"[^a-z0-9]+", " ", normalized.casefold()).strip()
    tokens = normalized.split()
    if tokens and tokens[0] in {"the", "a", "an"}:
        tokens = tokens[1:]
    return " ".join(tokens)


def _require_string(item: dict[str, Any], key: str, errors: list[str], label: str) -> None:
    value = item.get(key)
    if not isinstance(value, str) or not value.strip():
        errors.append(f"{label}: '{key}' must be a non-empty string")


def validate_question(
    item: dict[str, Any], index: int, allowed_domains: Iterable[str] = DOMAINS
) -> list[str]:
    """Return schema and consistency errors for a single question item."""
    allowed_domains = tuple(allowed_domains)
    errors: list[str] = []
    label = f"question[{index}]"
    if not isinstance(item, dict):
        return [f"{label}: must be an object"]

    if isinstance(item.get("id"), str) and item["id"].strip():
        label = f"question {item['id']}"
    else:
        errors.append(f"{label}: 'id' must be a non-empty string")

    for key in (
        "id",
        "domain",
        "direct_question",
        "paraphrase_question",
        "cloze_statement",
        "answer",
        "source",
    ):
        _require_string(item, key, errors, label)

    if errors:
        return errors

    if item["domain"] not in allowed_domains:
        errors.append(f"{label}: domain '{item['domain']}' is not one of {allowed_domains}")

    if not item["direct_question"].strip().endswith("?"):
        errors.append(f"{label}: direct_question must end with '?'")
    if not item["paraphrase_question"].strip().endswith("?"):
        errors.append(f"{label}: paraphrase_question must end with '?'")
    if (
        _validation_key(item["direct_question"])
        == _validation_key(item["paraphrase_question"])
    ):
        errors.append(f"{label}: paraphrase_question must differ from direct_question")
    if item["cloze_statement"].count(CLOZE_BLANK) != 1:
        errors.append(f"{label}: cloze_statement must contain exactly one '{CLOZE_BLANK}'")

    aliases = item.get("aliases")
    if not isinstance(aliases, list) or not all(
        isinstance(alias, str) and alias.strip() for alias in aliases
    ):
        errors.append(f"{label}: 'aliases' must be a list of non-empty strings")

    distractors = item.get("distractors")
    if (
        not isinstance(distractors, list)
        or len(distractors) != 3
        or not all(isinstance(value, str) and value.strip() for value in distractors)
    ):
        errors.append(f"{label}: 'distractors' must contain exactly three non-empty strings")

    if errors:
        return errors

    accepted_keys = {
        _validation_key(value) for value in (item["answer"], *aliases) if value.strip()
    }
    distractor_keys = [_validation_key(value) for value in distractors]
    if len(set(distractor_keys)) != 3:
        errors.append(f"{label}: distractors must be distinct after normalization")
    for distractor in distractors:
        if _validation_key(distractor) in accepted_keys:
            errors.append(
                f"{label}: distractor '{distractor}' duplicates an accepted answer"
            )
    return errors


def validate_questions(
    items: Iterable[dict[str, Any]], allowed_domains: Iterable[str] = DOMAINS
) -> list[str]:
    allowed_domains = tuple(allowed_domains)
    errors: list[str] = []
    seen_ids: set[str] = set()
    items_list = list(items)
    if not items_list:
        return ["dataset contains no questions"]

    for index, item in enumerate(items_list):
        errors.extend(validate_question(item, index, allowed_domains))
        if isinstance(item, dict) and isinstance(item.get("id"), str):
            question_id = item["id"]
            if question_id in seen_ids:
                errors.append(f"duplicate question id: {question_id}")
            seen_ids.add(question_id)
    return errors


def load_dataset(path: str | Path) -> Dataset:
    """Load and validate the factual QA dataset."""
    dataset_path = Path(path)
    with dataset_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    if not isinstance(payload, dict):
        raise DatasetError("dataset root must be a JSON object")
    raw_questions = payload.get("questions")
    if not isinstance(raw_questions, list):
        raise DatasetError("dataset must contain a 'questions' list")

    declared_domains = payload.get("domains")
    if declared_domains is None:
        allowed_domains: tuple[str, ...] = DOMAINS
    else:
        if (
            not isinstance(declared_domains, list)
            or not declared_domains
            or not all(isinstance(value, str) and value.strip() for value in declared_domains)
        ):
            raise DatasetError("dataset 'domains' must be a non-empty list of strings")
        allowed_domains = tuple(declared_domains)

    errors = validate_questions(raw_questions, allowed_domains)
    if errors:
        raise DatasetError("Invalid dataset:\n- " + "\n- ".join(errors))

    questions = tuple(
        Question(
            id=item["id"],
            domain=item["domain"],
            direct_question=item["direct_question"],
            paraphrase_question=item["paraphrase_question"],
            cloze_statement=item["cloze_statement"],
            answer=item["answer"],
            aliases=tuple(item["aliases"]),
            distractors=tuple(item["distractors"]),
            source=item["source"],
        )
        for item in raw_questions
    )
    return Dataset(
        path=dataset_path,
        version=str(payload.get("dataset_version", "unknown")),
        created_utc=str(payload.get("created_utc", "unknown")),
        description=str(payload.get("description", "")),
        curation_note=str(payload.get("curation_note", "")),
        verification_statement=str(payload.get("verification_statement", "")),
        questions=questions,
        domains=allowed_domains,
    )


def dataset_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()
