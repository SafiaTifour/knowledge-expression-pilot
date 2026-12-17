"""Deterministic answer normalization and evaluation.

A free-form response counts as correct when it states the canonical answer or
one of its accepted aliases, does not mention a distractor for the same item,
and does not negate the accepted alias. Answers that mention both an accepted
alias and a distractor, or that negate the alias, are flagged as
``needs_review`` instead of being forced into a verdict. Multiple-choice outputs
are parsed for an explicit option letter or an exact/unique option-text
reference.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Iterable, Sequence

from .dataset import Question
from .prompt_conditions import OPTION_LETTERS, PromptSpec

ANSWER_PREFIX_PATTERNS = (
    r"^(?:the\s+)?(?:correct\s+|final\s+)?answer(?:\s+is)?\s*[:\-]?\s+",
    r"^(?:the\s+)?(?:correct\s+|final\s+)?(?:option|choice)(?:\s+is)?\s*[:\-]?\s+",
)
NEGATION_RE = re.compile(
    r"\b(?:not|no|never|isn't|isnt|aren't|arent|cannot|can't|cant|"
    r"wrong|incorrect|rather than|instead of)\b"
)
NEGATION_TOKENS = {
    "not",
    "no",
    "never",
    "isn't",
    "isnt",
    "aren't",
    "arent",
    "cannot",
    "can't",
    "cant",
    "wrong",
    "incorrect",
}
NEGATION_PHRASES = {("rather", "than"), ("instead", "of")}
CONTRAST_TOKENS = {"but", "however", "though", "although"}
AFTER_ALIAS_NEGATION_RE = re.compile(
    r"^(?:(?:is|are|was|were)\s+)?"
    r"(?:not\s+(?:the\s+)?(?:answer|correct|right)\b|(?:incorrect|wrong)\b)"
)


def strip_diacritics(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def normalize_text(text: Any) -> str:
    """Normalize text for deterministic answer comparison.

    Steps: Unicode compatibility decomposition, diacritic removal, lowercasing,
    punctuation-to-space (decimal points between digits preserved), numeric
    canonicalization (``7.0`` -> ``7``), whitespace collapse, and removal of a
    single leading article.
    """
    if text is None:
        return ""
    value = strip_diacritics(str(text)).casefold()
    value = value.replace("&", " and ").replace("_", " ")
    value = value.replace("`", " ")
    # Collapse dotted initialisms ("U.S." -> "us", "U.K." -> "uk").
    value = re.sub(
        r"(?<!\w)[a-z](?:\.[a-z])+\.?(?!\w)",
        lambda match: match.group(0).replace(".", ""),
        value,
    )
    value = re.sub(r"[^\w\s.]", " ", value)
    value = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", value)
    value = re.sub(r"\s+", " ", value).strip()

    tokens: list[str] = []
    for token in value.split():
        if re.fullmatch(r"\d+(?:\.\d+)?", token):
            if "." in token:
                token = token.rstrip("0").rstrip(".")
                token = token or "0"
        tokens.append(token)

    if len(tokens) > 1 and tokens[0] in {"the", "a", "an"}:
        tokens = tokens[1:]
    return " ".join(tokens)


def accepted_answer_keys(question: Question) -> set[str]:
    keys = {normalize_text(value) for value in question.accepted_answers()}
    keys.discard("")
    return keys


def distractor_keys(question: Question) -> set[str]:
    keys = {normalize_text(value) for value in question.distractors}
    keys.discard("")
    return keys


def contains_phrase(haystack_normalized: str, needle_normalized: str) -> bool:
    """Return True when a normalized whole phrase occurs in normalized text."""
    if not haystack_normalized or not needle_normalized:
        return False
    pattern = r"(?<!\w)" + re.escape(needle_normalized) + r"(?!\w)"
    return re.search(pattern, haystack_normalized) is not None


def _first_nonempty_line(text: str) -> str:
    for line in text.splitlines():
        if line.strip():
            return line.strip()
    return ""


def clean_freeform_output(raw_output: str) -> str:
    """Extract a candidate answer from the first non-empty line of output."""
    text = str(raw_output or "").strip()
    line = _first_nonempty_line(text)
    if not line:
        return ""
    line = re.sub(r"^(?:[-*\u2022]|\d+[.)])\s+", "", line).strip()
    line = line.strip("`").strip()
    line = re.sub(r"^\*\*(.*)\*\*$", r"\1", line).strip()
    line = line.strip("\"'“”‘’").strip()
    for pattern in ANSWER_PREFIX_PATTERNS:
        updated = re.sub(pattern, "", line, flags=re.IGNORECASE).strip()
        if updated != line:
            line = updated
            break
    return line.strip()


def _alias_positions(tokens: Sequence[str], alias_tokens: Sequence[str]) -> list[int]:
    if not alias_tokens or len(alias_tokens) > len(tokens):
        return []
    width = len(alias_tokens)
    return [
        index
        for index in range(len(tokens) - width + 1)
        if list(tokens[index : index + width]) == list(alias_tokens)
    ]


def _alias_is_negated(normalized_output: str, alias: str) -> bool:
    """Return True when a negation cue locally scopes over the alias phrase.

    Only cues close to the alias count, so sentence predicates that happen to
    contain "not" after the alias (for example "Q does not appear ...") do not
    flip a stated answer into a negation. A contrastive marker before the alias
    resets earlier cues ("not Sydney but Canberra").
    """
    tokens = normalized_output.split()
    alias_tokens = alias.split()
    width = len(alias_tokens)
    for start in _alias_positions(tokens, alias_tokens):
        prefix = tokens[max(0, start - 4) : start]
        contrast = max(
            (index for index, token in enumerate(prefix) if token in CONTRAST_TOKENS),
            default=-1,
        )
        if contrast >= 0:
            prefix = prefix[contrast + 1 :]
        if any(token in NEGATION_TOKENS for token in prefix):
            return True
        if any(pair in NEGATION_PHRASES for pair in zip(prefix, prefix[1:])):
            return True
        if start + width < len(tokens):
            remainder = " ".join(tokens[start + width :])
            if AFTER_ALIAS_NEGATION_RE.match(remainder):
                return True
    return False


def evaluate_freeform_output(raw_output: str, question: Question) -> dict[str, Any]:
    """Evaluate a free-form answer against canonical answer and aliases.

    Correct when the answer contains an accepted alias with no distractor and
    no local negation of the alias. Alias-plus-distractor and negated-alias
    outputs are flagged ``needs_review``.
    """
    cleaned = clean_freeform_output(raw_output)
    normalized_output = normalize_text(raw_output)
    normalized_candidate = normalize_text(cleaned)
    accepted = accepted_answer_keys(question)
    distractors = distractor_keys(question)

    matched_aliases = sorted(
        key for key in accepted if contains_phrase(normalized_output, key)
    )
    matched_distractors = sorted(
        key for key in distractors if contains_phrase(normalized_output, key)
    )

    base: dict[str, Any] = {
        "evaluation_method": "freeform_alias_containment",
        "parsed_answer": cleaned or None,
        "normalized_output": normalized_output,
        "normalized_candidate": normalized_candidate,
        "accepted_answers_normalized": sorted(accepted),
        "matched_aliases": matched_aliases,
        "matched_distractors": matched_distractors,
        "selected_letter": None,
        "selected_option": None,
        "selected_index": None,
    }

    if not normalized_output:
        return {**base, "status": "incorrect", "strict_correct": False, "reason": "empty_output"}

    if matched_aliases:
        if matched_distractors:
            return {
                **base,
                "status": "needs_review",
                "strict_correct": False,
                "reason": "alias_and_distractor_present",
            }
        if any(_alias_is_negated(normalized_output, key) for key in matched_aliases):
            return {
                **base,
                "status": "needs_review",
                "strict_correct": False,
                "reason": "alias_present_with_negation",
            }
        reason = (
            "exact_normalized_match"
            if normalized_candidate in accepted and normalized_output == normalized_candidate
            else "alias_contained_no_distractor"
        )
        return {**base, "status": "correct", "strict_correct": True, "reason": reason}

    return {**base, "status": "incorrect", "strict_correct": False, "reason": "no_alias_match"}


def _letter_patterns() -> tuple[re.Pattern[str], ...]:
    return (
        re.compile(r"^\(?([a-d])\)?[\.\):\-]?\s*$", re.IGNORECASE),
        re.compile(r"^\(?([a-d])\)?[\.\):\-]\s+\S", re.IGNORECASE),
        re.compile(
            r"^(?:option|choice|answer)\s*(?:is)?\s*[:\-]?\s*\(?([a-d])\)?(?![a-z])",
            re.IGNORECASE,
        ),
        re.compile(
            r"^\(?([a-d])\)?\s+(?:is\s+)?(?:the\s+)?(?:correct\s+)?"
            r"(?:answer|option|choice)\b",
            re.IGNORECASE,
        ),
    )


def _explicit_letter_candidates(text: str) -> list[str]:
    candidates: list[str] = []
    stripped = text.strip()
    for pattern in _letter_patterns():
        match = pattern.search(stripped)
        if match:
            candidates.append(match.group(1).upper())
    for match in re.finditer(
        r"\b(?:option|choice)\s+\(?([a-d])\)?(?![a-z])",
        stripped,
        flags=re.IGNORECASE,
    ):
        candidates.append(match.group(1).upper())
    for match in re.finditer(
        r"\banswer\s*(?:is\s+|[:=\-]\s*)\(?([a-d])\)?(?![a-z])",
        stripped,
        flags=re.IGNORECASE,
    ):
        candidates.append(match.group(1).upper())
    return candidates


def parse_mc_selection(raw_output: str, option_order: Sequence[str]) -> dict[str, Any]:
    """Parse the selected option letter/index from a multiple-choice output."""
    raw = str(raw_output or "").strip()
    option_keys = [normalize_text(option) for option in option_order]
    result: dict[str, Any] = {
        "selected_letter": None,
        "selected_index": None,
        "selected_option": None,
        "parse_method": None,
        "candidates": [],
        "status": "unparsed",
        "reason": "",
    }
    if not raw:
        result["reason"] = "empty_output"
        return result

    cleaned = clean_freeform_output(raw)
    cleaned_norm = normalize_text(cleaned)
    full_norm = normalize_text(raw)

    if not cleaned_norm:
        result["reason"] = "no_parseable_text"
        return result

    letter_candidates = _explicit_letter_candidates(raw)
    if len(letter_candidates) == 0 and cleaned != raw:
        letter_candidates = _explicit_letter_candidates(cleaned)
    unique_letters = sorted(set(letter_candidates))
    if len(unique_letters) > 1:
        result["candidates"] = unique_letters
        result["status"] = "ambiguous"
        result["reason"] = "multiple_letter_candidates"
        return result
    if len(unique_letters) == 1:
        letter = unique_letters[0]
        if letter not in OPTION_LETTERS[: len(option_order)]:
            result["candidates"] = unique_letters
            result["status"] = "ambiguous"
            result["reason"] = "letter_out_of_range"
            return result
        index = OPTION_LETTERS.index(letter)
        result.update(
            {
                "selected_letter": letter,
                "selected_index": index,
                "selected_option": option_order[index],
                "parse_method": "explicit_letter",
                "candidates": unique_letters,
                "status": "selected",
                "reason": "explicit_option_letter",
            }
        )
        return result

    # Exact option text after stripping optional answer prefixes.
    exact_text_matches = [idx for idx, key in enumerate(option_keys) if key and key == cleaned_norm]
    if len(exact_text_matches) == 1:
        index = exact_text_matches[0]
        result.update(
            {
                "selected_letter": OPTION_LETTERS[index],
                "selected_index": index,
                "selected_option": option_order[index],
                "parse_method": "exact_option_text",
                "status": "selected",
                "reason": "exact_option_text_match",
            }
        )
        return result

    # Whole-phrase option mentions when exactly one option is mentioned and no
    # negation cue is present.
    mentioned = [
        idx
        for idx, key in enumerate(option_keys)
        if key and contains_phrase(full_norm, key)
    ]
    if len(mentioned) == 1 and NEGATION_RE.search(full_norm):
        result["candidates"] = [OPTION_LETTERS[idx] for idx in mentioned]
        result["status"] = "ambiguous"
        result["reason"] = "option_text_with_negation_cue"
        return result
    if len(mentioned) == 1:
        index = mentioned[0]
        result.update(
            {
                "selected_letter": OPTION_LETTERS[index],
                "selected_index": index,
                "selected_option": option_order[index],
                "parse_method": "unique_option_text_mention",
                "candidates": [OPTION_LETTERS[index]],
                "status": "selected",
                "reason": "unique_option_text_mention",
            }
        )
        return result
    if len(mentioned) > 1:
        result["candidates"] = [OPTION_LETTERS[idx] for idx in mentioned]
        result["status"] = "ambiguous"
        result["reason"] = "multiple_option_text_mentions"
        return result

    result["reason"] = "no_option_letter_or_text_found"
    return result


def evaluate_multiple_choice_output(
    raw_output: str,
    option_order: Sequence[str],
    correct_option_index: int,
) -> dict[str, Any]:
    """Evaluate a multiple-choice output against the known correct option."""
    selection = parse_mc_selection(raw_output, option_order)
    base: dict[str, Any] = {
        "evaluation_method": "mc_letter_or_option_extraction",
        "parsed_answer": (
            f"{selection['selected_letter']}. {selection['selected_option']}"
            if selection["selected_letter"] is not None
            else None
        ),
        "normalized_output": normalize_text(raw_output),
        "normalized_candidate": None,
        "accepted_answers_normalized": [],
        "matched_aliases": [],
        "matched_distractors": [],
        "option_order": list(option_order),
        "correct_option_index": correct_option_index,
        "correct_option_letter": OPTION_LETTERS[correct_option_index],
        "parse_method": selection["parse_method"],
        "candidates": selection["candidates"],
        "selected_letter": selection["selected_letter"],
        "selected_option": selection["selected_option"],
        "selected_index": selection["selected_index"],
    }

    if selection["status"] != "selected":
        return {
            **base,
            "status": "needs_review",
            "strict_correct": False,
            "reason": f"mc_{selection['status']}:{selection['reason']}",
        }

    if selection["selected_index"] == correct_option_index:
        return {
            **base,
            "status": "correct",
            "strict_correct": True,
            "reason": f"mc_correct:{selection['reason']}",
        }

    return {
        **base,
        "status": "incorrect",
        "strict_correct": False,
        "reason": f"mc_wrong_option:{selection['reason']}",
    }


def evaluate_response(
    question: Question,
    prompt_spec: PromptSpec,
    raw_output: str,
) -> dict[str, Any]:
    """Evaluate one model response under its experimental condition."""
    if prompt_spec.condition == "D":
        assert prompt_spec.correct_option_index is not None
        assert prompt_spec.option_order
        evaluation = evaluate_multiple_choice_output(
            raw_output,
            prompt_spec.option_order,
            prompt_spec.correct_option_index,
        )
    else:
        evaluation = evaluate_freeform_output(raw_output, question)
        evaluation.update(
            {
                "option_order": [],
                "correct_option_index": None,
                "correct_option_letter": None,
                "parse_method": None,
                "candidates": [],
            }
        )

    return {
        "question_id": question.id,
        "domain": question.domain,
        "condition": prompt_spec.condition,
        "condition_name": prompt_spec.condition_name,
        "raw_output": raw_output,
        **evaluation,
    }


def summarize_statuses(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Small helper used by tests and reports."""
    records_list = list(records)
    counts = {"correct": 0, "incorrect": 0, "needs_review": 0}
    for record in records_list:
        status = record.get("status")
        if status not in counts:
            raise ValueError(f"Unknown evaluation status: {status!r}")
        counts[status] += 1
    total = len(records_list)
    return {
        "n": total,
        **counts,
        "strict_accuracy": counts["correct"] / total if total else 0.0,
        "needs_review_rate": counts["needs_review"] / total if total else 0.0,
    }
