from __future__ import annotations

import csv
import json

import pytest

from src.analysis import (
    build_status_matrix,
    consistency_summary,
    failure_summary,
    holm_adjust,
    mcnemar_exact,
    paired_comparison,
    paired_comparisons,
    recovery_summary,
    run_analysis,
    summarize_condition,
    wilson_interval,
)

CODE_TO_STATUS = {"C": "correct", "I": "incorrect", "R": "needs_review"}

# Patterns in A, B, C, D order.
SYNTHETIC_PATTERNS = {
    "q1": "CCCC",
    "q2": "IIII",
    "q3": "ICCC",
    "q4": "ICII",
    "q5": "IRII",
    "q6": "RIII",
}


def make_records(patterns=None):
    patterns = patterns or SYNTHETIC_PATTERNS
    records = []
    for index, (question_id, pattern) in enumerate(patterns.items()):
        domain = "geography" if index < 3 else "science"
        for condition, code in zip("ABCD", pattern):
            records.append(
                {
                    "question_id": question_id,
                    "domain": domain,
                    "condition": condition,
                    "evaluation": {
                        "status": CODE_TO_STATUS[code],
                        "parsed_answer": CODE_TO_STATUS[code],
                        "reason": f"synthetic_{CODE_TO_STATUS[code]}",
                    },
                }
            )
    return records


def test_wilson_interval_known_values_and_bounds():
    low, high = wilson_interval(50, 100, 0.95)
    assert low == pytest.approx(0.4038, abs=5e-4)
    assert high == pytest.approx(0.5962, abs=5e-4)

    low, high = wilson_interval(0, 10, 0.95)
    assert low == pytest.approx(0.0)
    assert 0.27 < high < 0.29

    low, high = wilson_interval(10, 10, 0.95)
    assert 0.71 < low < 0.73
    assert high == pytest.approx(1.0)
    assert wilson_interval(0, 0) == (None, None)


def test_mcnemar_exact_known_values():
    # 2 * sum_{k=0}^{2} C(12, k) / 2^12 = 158 / 4096
    assert mcnemar_exact(10, 2) == pytest.approx(158 / 4096)
    assert mcnemar_exact(5, 5) == pytest.approx(1.0)
    assert mcnemar_exact(0, 0) == pytest.approx(1.0)
    assert mcnemar_exact(2, 10) == pytest.approx(158 / 4096)


def test_holm_adjust_known_values():
    adjusted = holm_adjust({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adjusted["a"]["p_adjusted_holm"] == pytest.approx(0.03)
    assert adjusted["c"]["p_adjusted_holm"] == pytest.approx(0.06)
    assert adjusted["b"]["p_adjusted_holm"] == pytest.approx(0.06)
    assert adjusted["a"]["rank"] == 1
    assert adjusted["c"]["rank"] == 2
    assert adjusted["b"]["rank"] == 3


def test_build_status_matrix_detects_missing_and_duplicate_records():
    records = make_records()
    question_ids, matrix = build_status_matrix(records)
    assert question_ids == ["q1", "q2", "q3", "q4", "q5", "q6"]
    assert matrix["q3"] == {
        "A": "incorrect",
        "B": "correct",
        "C": "correct",
        "D": "correct",
    }
    with pytest.raises(ValueError, match="Incomplete condition matrix"):
        build_status_matrix(records[:-1])
    with pytest.raises(ValueError, match="Duplicate record"):
        build_status_matrix(records + [records[0]])


def test_summarize_condition_strict_accuracy_and_review():
    records = make_records()
    summary = summarize_condition(records, "A")
    assert summary["n"] == 6
    assert summary["correct"] == 1
    assert summary["incorrect"] == 4
    assert summary["needs_review"] == 1
    assert summary["accuracy"] == pytest.approx(1 / 6)
    assert summary["failure_not_correct"] == 5
    assert summary["failure_rate_not_correct"] == pytest.approx(5 / 6)
    assert 0.0 <= summary["accuracy_ci_low"] < summary["accuracy"] < summary["accuracy_ci_high"] <= 1.0


def test_consistency_summary_counts_and_pairwise_agreement():
    summary = consistency_summary(make_records())
    assert summary["all_correct"] == 1
    assert summary["all_strict_incorrect"] == 1
    assert summary["all_needs_review"] == 0
    assert summary["consistent_outcome_count"] == 2
    assert summary["mixed_outcome_count"] == 4
    assert summary["distinct_patterns"] == 6
    pattern_counts = {row["pattern"]: row["count"] for row in summary["patterns"]}
    assert pattern_counts == {
        "CCCC": 1,
        "IIII": 1,
        "ICCC": 1,
        "ICII": 1,
        "IRII": 1,
        "RIII": 1,
    }
    assert summary["pairwise_strict_binary_agreement"]["A_vs_B"]["agree_count"] == 4
    assert summary["pairwise_strict_binary_agreement"]["A_vs_D"]["agree_count"] == 5


def test_recovery_summary_explicit_numerator_and_denominator():
    summary = recovery_summary(make_records())
    assert summary["direct_correct_count"] == 1
    assert summary["direct_strict_incorrect_denominator"] == 4
    assert summary["direct_strict_incorrect_ids"] == ["q2", "q3", "q4", "q5"]
    assert summary["direct_needs_review_excluded"] == 1
    assert summary["direct_needs_review_ids"] == ["q6"]

    assert summary["by_alternative"]["B"]["numerator"] == 2
    assert summary["by_alternative"]["B"]["denominator"] == 4
    assert summary["by_alternative"]["B"]["question_ids"] == ["q3", "q4"]
    assert summary["by_alternative"]["C"]["numerator"] == 1
    assert summary["by_alternative"]["C"]["question_ids"] == ["q3"]
    assert summary["by_alternative"]["D"]["numerator"] == 1
    assert summary["by_alternative"]["D"]["question_ids"] == ["q3"]

    assert summary["any_alternative"]["numerator"] == 2
    assert summary["any_alternative"]["denominator"] == 4
    assert summary["any_alternative"]["rate"] == pytest.approx(0.5)
    assert summary["any_alternative"]["question_ids"] == ["q3", "q4"]
    assert summary["not_recovered"]["numerator"] == 2
    assert summary["not_recovered"]["question_ids"] == ["q2", "q5"]


def test_recovery_summary_handles_zero_denominator():
    summary = recovery_summary(make_records({"q1": "CCCC"}))
    assert summary["direct_strict_incorrect_denominator"] == 0
    assert summary["any_alternative"]["numerator"] == 0
    assert summary["any_alternative"]["rate"] is None
    assert summary["by_alternative"]["B"]["rate"] is None


def test_failure_summary_definitions():
    summary = failure_summary(make_records())
    assert summary["all_four_strict_incorrect"]["numerator"] == 1
    assert summary["all_four_strict_incorrect"]["question_ids"] == ["q2"]
    assert summary["all_four_not_correct_including_needs_review"]["numerator"] == 3
    assert summary["all_four_not_correct_including_needs_review"]["question_ids"] == [
        "q2",
        "q5",
        "q6",
    ]
    assert summary["questions_with_any_needs_review"]["numerator"] == 2
    assert summary["questions_with_any_needs_review"]["question_ids"] == ["q5", "q6"]
    assert summary["per_condition_not_correct"]["A"]["not_correct"] == 5
    assert summary["per_condition_not_correct"]["B"]["not_correct"] == 3
    assert summary["per_condition_not_correct"]["C"]["not_correct"] == 4
    assert summary["per_condition_not_correct"]["D"]["not_correct"] == 4


def test_paired_comparison_counts_and_direction():
    records = make_records()
    comparison = paired_comparison(records, "A", "D", n_boot=2000)
    assert comparison["n"] == 6
    assert comparison["n11_both_correct"] == 1
    assert comparison["n10_first_correct_second_incorrect"] == 0
    assert comparison["n01_first_incorrect_second_correct"] == 1
    assert comparison["n00_both_incorrect"] == 4
    assert comparison["accuracy_difference_first_minus_second"] == pytest.approx(-1 / 6)
    assert comparison["mcnemar_exact_p"] == pytest.approx(1.0)
    assert comparison["difference_ci_low"] <= comparison["accuracy_difference_first_minus_second"]
    assert comparison["difference_ci_high"] >= comparison["accuracy_difference_first_minus_second"]
    assert comparison["complete_case_sensitivity_excluding_needs_review"]["n"] == 5


def test_paired_comparisons_apply_holm_family_correction():
    result = paired_comparisons(make_records(), n_boot=500)
    assert result["family_size"] == 6
    assert len(result["comparisons"]) == 6
    for comparison in result["comparisons"].values():
        assert comparison["p_adjusted_holm"] >= comparison["p_value"]
        assert comparison["p_adjusted_holm"] <= 1.0


def test_run_analysis_writes_metrics_csv_and_figures(tmp_path):
    summary = run_analysis(
        make_records(),
        tmp_path,
        run_name="synthetic",
        seed=7,
        n_boot=500,
        confidence=0.95,
        make_figures=True,
    )
    summary_path = tmp_path / "metrics" / "synthetic_summary.json"
    per_item_path = tmp_path / "metrics" / "synthetic_per_item.csv"
    assert summary_path.exists()
    assert per_item_path.exists()
    assert summary["n_questions"] == 6
    assert summary["overall"]["A"]["correct"] == 1
    assert summary["recovery"]["any_alternative"]["numerator"] == 2

    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert payload["run_name"] == "synthetic"
    assert payload["output_files"]["summary_json"].endswith("synthetic_summary.json")

    with per_item_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 6
    by_id = {row["question_id"]: row for row in rows}
    assert by_id["q3"]["pattern"] == "ICCC"
    assert by_id["q3"]["recovered_any_from_a_failure"] == "True"
    assert by_id["q2"]["recovered_any_from_a_failure"] == "False"
    assert by_id["q6"]["A_status"] == "needs_review"

    for name in (
        "synthetic_accuracy_by_condition.png",
        "synthetic_accuracy_by_domain.png",
        "synthetic_response_patterns.png",
        "synthetic_recovery.png",
    ):
        figure_path = tmp_path / "figures" / name
        assert figure_path.exists()
        assert figure_path.stat().st_size > 1000
