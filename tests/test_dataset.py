from __future__ import annotations

import json

from src.dataset import (
    CLOZE_BLANK,
    DOMAINS,
    dataset_sha256,
    validate_questions,
)
from src.evaluation import accepted_answer_keys, contains_phrase, normalize_text
from src.prompt_conditions import build_prompt


def test_dataset_has_balanced_pilot_size(dataset):
    assert 50 <= len(dataset.questions) <= 100
    counts = dataset.domain_counts()
    assert set(counts) == set(DOMAINS)
    assert all(count == 15 for count in counts.values())
    assert len(dataset.questions) == 60


def test_dataset_ids_and_raw_schema_are_valid(dataset, dataset_path):
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    assert validate_questions(raw["questions"]) == []
    ids = [question.id for question in dataset.questions]
    assert len(ids) == len(set(ids))
    assert len(dataset.by_id()) == len(ids)


def test_every_question_has_distinct_formulations_and_one_cloze_blank(dataset):
    for question in dataset.questions:
        assert question.direct_question.endswith("?")
        assert question.paraphrase_question.endswith("?")
        assert question.cloze_statement.count(CLOZE_BLANK) == 1
        assert (
            normalize_text(question.direct_question)
            != normalize_text(question.paraphrase_question)
        )
        assert len(question.distractors) == 3
        assert len(set(question.distractors)) == 3
        assert question.source.strip()


def test_accepted_answers_do_not_overlap_distractors(dataset):
    for question in dataset.questions:
        accepted = accepted_answer_keys(question)
        distractors = {normalize_text(value) for value in question.distractors}
        assert accepted
        assert accepted.isdisjoint(distractors)
        assert len(distractors) == 3


def test_free_form_prompts_do_not_leak_accepted_answers(dataset):
    seed = 20261217
    for question in dataset.questions:
        accepted = accepted_answer_keys(question)
        for condition in ("A", "B", "C"):
            prompt = build_prompt(question, condition, seed)
            prompt_norm = normalize_text(
                prompt.system_prompt + " " + prompt.user_prompt
            )
            leaked = [
                key for key in accepted if contains_phrase(prompt_norm, key)
            ]
            assert not leaked, (
                f"{question.id} condition {condition} leaks {leaked} in prompt"
            )


def test_multiple_choice_prompts_offer_exactly_one_correct_option(dataset):
    seed = 20261217
    for question in dataset.questions:
        prompt = build_prompt(question, "D", seed)
        accepted = accepted_answer_keys(question)
        option_keys = [normalize_text(option) for option in prompt.option_order]
        assert len(option_keys) == 4
        assert len(set(option_keys)) == 4
        matching = [key for key in option_keys if key in accepted]
        assert len(matching) == 1
        assert prompt.option_order[prompt.correct_option_index] == question.answer
        assert prompt.correct_option_letter is not None
        assert prompt.user_prompt.count("A. ") == 1
        assert prompt.user_prompt.count("B. ") == 1
        assert prompt.user_prompt.count("C. ") == 1
        assert prompt.user_prompt.count("D. ") == 1


def test_verification_statement_is_explicitly_not_independent(dataset):
    statement = dataset.verification_statement.lower()
    assert "not independently verified" in statement
    assert "curated" in statement


def test_dataset_hash_is_stable(dataset_path):
    first = dataset_sha256(dataset_path)
    second = dataset_sha256(dataset_path)
    assert first == second
    assert len(first) == 64
