from __future__ import annotations

from collections import Counter

from src.prompt_conditions import (
    CONDITION_NAMES,
    CONDITION_ORDER,
    OPTION_LETTERS,
    SYSTEM_CLOZE,
    SYSTEM_MC,
    SYSTEM_PROMPTS,
    SYSTEM_QA,
    build_all_prompts,
    build_prompt,
    deterministic_shuffle_seed,
    ordered_mc_options,
)


def test_condition_metadata_and_system_prompts():
    assert CONDITION_ORDER == ("A", "B", "C", "D")
    assert CONDITION_NAMES == {
        "A": "direct_qa",
        "B": "paraphrase_qa",
        "C": "cloze",
        "D": "multiple_choice",
    }
    assert SYSTEM_PROMPTS["A"] == SYSTEM_QA
    assert SYSTEM_PROMPTS["B"] == SYSTEM_QA
    assert SYSTEM_PROMPTS["C"] == SYSTEM_CLOZE
    assert SYSTEM_PROMPTS["D"] == SYSTEM_MC
    assert SYSTEM_QA != SYSTEM_CLOZE
    assert len({SYSTEM_QA, SYSTEM_CLOZE, SYSTEM_MC}) == 3


def test_prompt_construction_for_each_condition(dataset):
    seed = 20261217
    for question in dataset.questions:
        prompts = build_all_prompts(question, seed)
        assert set(prompts) == set(CONDITION_ORDER)

        assert prompts["A"].user_prompt == question.direct_question
        assert prompts["B"].user_prompt == question.paraphrase_question
        assert prompts["C"].user_prompt == question.cloze_statement
        assert prompts["D"].user_prompt.startswith(question.direct_question + "\n\n")

        assert prompts["A"].system_prompt == prompts["B"].system_prompt
        assert prompts["A"].messages[0] == {
            "role": "system",
            "content": SYSTEM_QA,
        }
        assert prompts["A"].messages[1] == {
            "role": "user",
            "content": question.direct_question,
        }
        assert len(prompts["D"].messages) == 2
        for condition in CONDITION_ORDER:
            assert prompts[condition].condition == condition
            assert prompts[condition].question_id == question.id
            assert prompts[condition].messages[0]["role"] == "system"
            assert prompts[condition].messages[1]["role"] == "user"


def test_multiple_choice_prompt_layout_and_correct_answer(dataset):
    seed = 20261217
    for question in dataset.questions:
        prompt = build_prompt(question, "D", seed)
        lines = prompt.user_prompt.split("\n")
        assert lines[0] == question.direct_question
        assert lines[1] == ""
        option_lines = lines[2:]
        assert len(option_lines) == 4
        for letter, line, option in zip(OPTION_LETTERS, option_lines, prompt.option_order):
            assert line == f"{letter}. {option}"
        assert prompt.correct_option_letter == OPTION_LETTERS[prompt.correct_option_index]
        assert prompt.option_order[prompt.correct_option_index] == question.answer
        assert set(prompt.option_order) == {question.answer, *question.distractors}


def test_option_order_is_deterministic_and_varies_across_questions(dataset):
    seed = 20261217
    for question in dataset.questions:
        first = ordered_mc_options(question, seed)
        second = ordered_mc_options(question, seed)
        assert first == second
        assert deterministic_shuffle_seed(seed, question.id) == deterministic_shuffle_seed(
            seed, question.id
        )

    letters = Counter()
    different_seed_changes_order = False
    for question in dataset.questions:
        options_a, _, _ = ordered_mc_options(question, seed)
        options_b, _, _ = ordered_mc_options(question, seed + 1)
        if options_a != options_b:
            different_seed_changes_order = True
        prompt = build_prompt(question, "D", seed)
        letters[prompt.correct_option_letter] += 1

    assert different_seed_changes_order
    assert len(letters) >= 3
    assert sum(letters.values()) == len(dataset.questions)


def test_option_order_uses_all_four_correct_letters_reasonably(dataset):
    seed = 20261217
    letters = Counter(
        build_prompt(question, "D", seed).correct_option_letter
        for question in dataset.questions
    )
    # A deterministic shuffle should not collapse the correct answer onto one letter.
    assert set(letters) == set(OPTION_LETTERS)
    assert all(count >= 5 for count in letters.values())
