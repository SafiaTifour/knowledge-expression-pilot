from __future__ import annotations

import pytest

from src.evaluation import (
    clean_freeform_output,
    evaluate_freeform_output,
    evaluate_multiple_choice_output,
    evaluate_response,
    normalize_text,
    parse_mc_selection,
    summarize_statuses,
)
from src.prompt_conditions import build_prompt


def test_normalize_text_basic_rules():
    assert normalize_text("  Canberra  ") == "canberra"
    assert normalize_text("CANBERRA!") == "canberra"
    assert normalize_text("The Canberra") == "canberra"
    assert normalize_text("the   Pacific   Ocean.") == "pacific ocean"
    assert normalize_text("Jean-Paul") == "jean paul"
    assert normalize_text("A") == "a"
    assert normalize_text("") == ""
    assert normalize_text(None) == ""


def test_normalize_text_diacritics_unicode_and_numbers():
    assert normalize_text("Brasília") == "brasilia"
    assert normalize_text("Brasilia") == "brasilia"
    assert normalize_text("H₂O") == "h2o"
    assert normalize_text("H2O") == "h2o"
    assert normalize_text("7.0") == "7"
    assert normalize_text("7") == "7"
    assert normalize_text("eighty-eight") == "eighty eight"
    assert normalize_text("eighty eight") == "eighty eight"
    assert normalize_text("nineteen forty-five") == "nineteen forty five"
    assert normalize_text("U.S. dollar") == "us dollar"
    assert normalize_text("the U.S.") == "us"
    assert normalize_text("U.K.") == "uk"


def test_freeform_exact_aliases_and_prefixes(dataset):
    canberra = dataset.by_id()["geo_01"]
    amazon = dataset.by_id()["geo_02"]
    water = dataset.by_id()["sci_04"]
    q_letter = dataset.by_id()["gen_09"]
    year = dataset.by_id()["his_04"]

    result = evaluate_freeform_output("Canberra", canberra)
    assert result["status"] == "correct"
    assert result["strict_correct"] is True
    assert result["reason"] == "exact_normalized_match"

    assert evaluate_freeform_output("  canberra. ", canberra)["status"] == "correct"
    assert evaluate_freeform_output("The answer is Canberra.", canberra)["status"] == "correct"
    assert evaluate_freeform_output("Answer: Canberra", canberra)["status"] == "correct"
    assert evaluate_freeform_output("Amazon", amazon)["status"] == "correct"
    assert evaluate_freeform_output("the Amazon", amazon)["status"] == "correct"
    assert evaluate_freeform_output("Amazon River", amazon)["status"] == "correct"
    assert evaluate_freeform_output("H₂O", water)["status"] == "correct"
    assert evaluate_freeform_output("H2O", water)["status"] == "correct"
    assert evaluate_freeform_output("Q", q_letter)["status"] == "correct"
    assert evaluate_freeform_output("The letter Q", q_letter)["status"] == "correct"
    assert evaluate_freeform_output("1945", year)["status"] == "correct"
    assert evaluate_freeform_output("nineteen forty-five", year)["status"] == "correct"
    assert clean_freeform_output("The answer is Canberra.") == "Canberra."


def test_freeform_wrong_answers_are_incorrect(dataset):
    canberra = dataset.by_id()["geo_01"]
    amazon = dataset.by_id()["geo_02"]
    water = dataset.by_id()["sci_04"]

    wrong = evaluate_freeform_output("Sydney", canberra)
    assert wrong["status"] == "incorrect"
    assert wrong["strict_correct"] is False
    assert wrong["reason"] == "no_alias_match"
    assert wrong["matched_distractors"] == ["sydney"]

    assert evaluate_freeform_output("Nile", amazon)["status"] == "incorrect"
    assert evaluate_freeform_output("CO2", water)["status"] == "incorrect"
    assert evaluate_freeform_output("", canberra)["status"] == "incorrect"
    assert evaluate_freeform_output("   ", canberra)["reason"] == "empty_output"


def test_freeform_sentence_answers_are_correct_unless_ambiguous(dataset):
    canberra = dataset.by_id()["geo_01"]
    amazon = dataset.by_id()["geo_02"]
    egypt = dataset.by_id()["his_02"]
    q_letter = dataset.by_id()["gen_09"]

    embedded = evaluate_freeform_output(
        "The capital of Australia is Canberra.", canberra
    )
    assert embedded["status"] == "correct"
    assert embedded["strict_correct"] is True
    assert embedded["reason"] == "alias_contained_no_distractor"
    assert embedded["matched_aliases"] == ["canberra"]

    sentence = evaluate_freeform_output(
        "The longest river in South America is the Amazon.", amazon
    )
    assert sentence["status"] == "correct"
    assert sentence["strict_correct"] is True
    assert sentence["reason"] == "alias_contained_no_distractor"

    egypt_sentence = evaluate_freeform_output(
        "The ancient Egyptian civilization built the Great Pyramids at Giza.", egypt
    )
    assert egypt_sentence["status"] == "correct"
    assert egypt_sentence["parsed_answer"] is not None

    predicate_negation = evaluate_freeform_output(
        "The letter **Q** does not appear in the name of any U.S. state.", q_letter
    )
    assert predicate_negation["status"] == "correct"
    assert predicate_negation["reason"] == "alias_contained_no_distractor"

    negated = evaluate_freeform_output("Not Canberra", canberra)
    assert negated["status"] == "needs_review"
    assert negated["strict_correct"] is False
    assert negated["reason"] == "alias_present_with_negation"

    negated_sentence = evaluate_freeform_output("The answer is not Canberra.", canberra)
    assert negated_sentence["status"] == "needs_review"
    assert negated_sentence["reason"] == "alias_present_with_negation"

    negated_letter = evaluate_freeform_output("Not the letter Q", q_letter)
    assert negated_letter["status"] == "needs_review"
    assert negated_letter["reason"] == "alias_present_with_negation"

    negated_after = evaluate_freeform_output("Q is not the answer.", q_letter)
    assert negated_after["status"] == "needs_review"
    assert negated_after["reason"] == "alias_present_with_negation"

    contrast_before = evaluate_freeform_output("The capital is not Sydney but Canberra.", canberra)
    assert contrast_before["status"] == "needs_review"
    assert contrast_before["reason"] == "alias_and_distractor_present"

    both = evaluate_freeform_output("Canberra, not Sydney.", canberra)
    assert both["status"] == "needs_review"
    assert both["strict_correct"] is False
    assert both["reason"] == "alias_and_distractor_present"
    assert both["matched_aliases"] == ["canberra"]
    assert both["matched_distractors"] == ["sydney"]

    distractor_only = evaluate_freeform_output("The Paraná River is the longest.", amazon)
    assert distractor_only["status"] == "incorrect"
    assert distractor_only["strict_correct"] is False


MC_OPTIONS = ("Sydney", "Canberra", "Melbourne", "Perth")
MC_CORRECT_INDEX = 1


def test_mc_extracts_explicit_letters_and_option_text():
    correct_outputs = [
        "B",
        "b",
        "(B)",
        "B.",
        "B. Canberra",
        "Answer: B",
        "The answer is B.",
        "Option B is correct.",
        "The correct option is B.",
        "Canberra",
        "The answer is Canberra.",
        "Canberra is the correct answer.",
        "The answer is B, not A.",
    ]
    for raw in correct_outputs:
        result = evaluate_multiple_choice_output(raw, MC_OPTIONS, MC_CORRECT_INDEX)
        assert result["status"] == "correct", raw
        assert result["strict_correct"] is True, raw
        assert result["selected_letter"] == "B", raw
        assert result["selected_option"] == "Canberra", raw


def test_mc_wrong_selection_is_incorrect():
    for raw in ("A", "A.", "Sydney", "A. Sydney", "The answer is A."):
        result = evaluate_multiple_choice_output(raw, MC_OPTIONS, MC_CORRECT_INDEX)
        assert result["status"] == "incorrect", raw
        assert result["strict_correct"] is False, raw
        assert result["selected_letter"] == "A", raw


def test_mc_unparseable_or_ambiguous_outputs_are_flagged():
    for raw in (
        "",
        "I don't know.",
        "E",
        "B or C",
        "The answer is not B.",
        "The answer is Canberra, not Sydney.",
        "A is wrong, B is correct.",
    ):
        selection = parse_mc_selection(raw, MC_OPTIONS)
        result = evaluate_multiple_choice_output(raw, MC_OPTIONS, MC_CORRECT_INDEX)
        assert selection["status"] in {"unparsed", "ambiguous"}, raw
        assert result["status"] == "needs_review", raw
        assert result["strict_correct"] is False, raw
        assert result["reason"].startswith("mc_"), raw


def test_mc_parser_reports_selected_option_and_index():
    selection = parse_mc_selection("B. Canberra", MC_OPTIONS)
    assert selection["selected_letter"] == "B"
    assert selection["selected_index"] == 1
    assert selection["selected_option"] == "Canberra"
    assert selection["status"] == "selected"


def test_evaluate_response_uses_condition_specific_evaluator(dataset):
    question = dataset.by_id()["geo_01"]
    prompt_d = build_prompt(question, "D", 20261217)
    correct_letter = prompt_d.correct_option_letter
    result = evaluate_response(question, prompt_d, correct_letter)
    assert result["condition"] == "D"
    assert result["status"] == "correct"
    assert result["evaluation_method"] == "mc_letter_or_option_extraction"

    prompt_a = build_prompt(question, "A", 20261217)
    result_a = evaluate_response(question, prompt_a, "Canberra")
    assert result_a["condition"] == "A"
    assert result_a["status"] == "correct"
    assert result_a["evaluation_method"] == "freeform_alias_containment"


def test_summarize_statuses_counts_and_accuracy():
    records = [
        {"status": "correct"},
        {"status": "correct"},
        {"status": "incorrect"},
        {"status": "needs_review"},
    ]
    summary = summarize_statuses(records)
    assert summary["n"] == 4
    assert summary["correct"] == 2
    assert summary["incorrect"] == 1
    assert summary["needs_review"] == 1
    assert summary["strict_accuracy"] == pytest.approx(0.5)
    assert summary["needs_review_rate"] == pytest.approx(0.25)
