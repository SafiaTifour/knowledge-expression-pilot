from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.dataset import CLOZE_BLANK, DOMAINS, load_dataset, validate_questions
from src.evaluation import accepted_answer_keys, contains_phrase, normalize_text
from src.prompt_conditions import build_prompt

ROOT = Path(__file__).resolve().parents[1]
DATASET_SPECS = [
    ("challenge", ROOT / "data" / "challenge_questions.json", 60, 15),
    ("hard", ROOT / "data" / "hard_questions.json", 80, 20),
]


@pytest.fixture(scope="module", params=DATASET_SPECS, ids=[spec[0] for spec in DATASET_SPECS])
def extra_dataset(request):
    _, path, expected_total, per_domain = request.param
    return path, load_dataset(path), expected_total, per_domain


def test_extra_dataset_schema_and_balance(extra_dataset):
    path, dataset, expected_total, per_domain = extra_dataset
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert validate_questions(raw["questions"]) == []
    assert len(dataset.questions) == expected_total
    counts = dataset.domain_counts()
    assert set(counts) == set(DOMAINS)
    assert all(count == per_domain for count in counts.values())
    ids = [question.id for question in dataset.questions]
    assert len(ids) == len(set(ids))
    assert "not independently verified" in dataset.verification_statement.lower()


def test_extra_prompts_do_not_leak_answers_or_distractors(extra_dataset):
    _, dataset, _, _ = extra_dataset
    seed = 20261217
    for question in dataset.questions:
        accepted = accepted_answer_keys(question)
        distractors = {normalize_text(value) for value in question.distractors}
        assert question.direct_question.endswith("?")
        assert question.paraphrase_question.endswith("?")
        assert question.cloze_statement.count(CLOZE_BLANK) == 1
        assert normalize_text(question.direct_question) != normalize_text(
            question.paraphrase_question
        )
        assert len(question.distractors) == 3
        assert len({normalize_text(value) for value in question.distractors}) == 3
        assert accepted.isdisjoint(distractors)
        for condition in ("A", "B", "C"):
            prompt = build_prompt(question, condition, seed)
            prompt_norm = normalize_text(
                prompt.system_prompt + " " + prompt.user_prompt
            )
            assert not [key for key in accepted if contains_phrase(prompt_norm, key)], (
                question.id,
                condition,
            )
            assert not [key for key in distractors if contains_phrase(prompt_norm, key)], (
                question.id,
                condition,
            )


def test_extra_multiple_choice_options_are_valid(extra_dataset):
    _, dataset, _, _ = extra_dataset
    seed = 20261217
    for question in dataset.questions:
        prompt = build_prompt(question, "D", seed)
        option_keys = [normalize_text(option) for option in prompt.option_order]
        assert len(option_keys) == 4
        assert len(set(option_keys)) == 4
        assert prompt.option_order[prompt.correct_option_index] == question.answer
        assert prompt.correct_option_letter in {"A", "B", "C", "D"}
