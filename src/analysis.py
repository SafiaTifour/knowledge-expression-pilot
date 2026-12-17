"""Metrics, paired statistics, and figures for the behavioral pilot."""

from __future__ import annotations

import csv
import itertools
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import NormalDist
from typing import Any, Iterable, Sequence

import numpy as np

from .dataset import DOMAINS
from .prompt_conditions import CONDITION_NAMES, CONDITION_ORDER

STATUS_CODE = {"correct": "C", "incorrect": "I", "needs_review": "R"}
CODE_STATUS = {code: status for status, code in STATUS_CODE.items()}
CONDITION_LABELS = {
    "A": "A Direct QA",
    "B": "B Paraphrase",
    "C": "C Cloze",
    "D": "D Multiple choice",
}
CONDITION_COLORS = {"A": "#4C72B0", "B": "#55A868", "C": "#C44E52", "D": "#8172B2"}
DOMAIN_LABELS = {
    "geography": "Geography",
    "science": "Science",
    "history": "History",
    "general_knowledge": "General knowledge",
    "physics": "Physics",
    "chemistry": "Chemistry",
    "medicine": "Physiology or Medicine",
    "literature": "Literature",
    "peace": "Peace",
    "economics": "Economic Sciences",
}


def load_records(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on line {line_number} of {path}") from error
    return records


def wilson_interval(
    successes: int, total: int, confidence: float = 0.95
) -> tuple[float | None, float | None]:
    """Wilson score interval for a binomial proportion."""
    if total <= 0:
        return None, None
    if not 0 <= successes <= total:
        raise ValueError("successes must be between 0 and total")
    z = NormalDist().inv_cdf(1.0 - (1.0 - confidence) / 2.0)
    p = successes / total
    denominator = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denominator
    margin = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def _condition_records(
    records: Iterable[dict[str, Any]], condition: str
) -> list[dict[str, Any]]:
    selected = []
    for record in records:
        if record.get("condition") == condition:
            selected.append(record)
    return selected


def summarize_condition(
    records: Sequence[dict[str, Any]],
    condition: str,
    confidence: float = 0.95,
) -> dict[str, Any]:
    subset = _condition_records(records, condition)
    total = len(subset)
    counts = {"correct": 0, "incorrect": 0, "needs_review": 0}
    for record in subset:
        status = record["evaluation"]["status"]
        if status not in counts:
            raise ValueError(f"Unknown status {status!r}")
        counts[status] += 1
    accuracy = counts["correct"] / total if total else None
    low, high = wilson_interval(counts["correct"], total, confidence)
    return {
        "condition": condition,
        "condition_name": CONDITION_NAMES[condition],
        "n": total,
        "correct": counts["correct"],
        "incorrect": counts["incorrect"],
        "needs_review": counts["needs_review"],
        "accuracy": accuracy,
        "accuracy_pct": 100.0 * accuracy if accuracy is not None else None,
        "correct_pct": 100.0 * accuracy if accuracy is not None else None,
        "incorrect_pct": 100.0 * counts["incorrect"] / total if total else None,
        "needs_review_pct": 100.0 * counts["needs_review"] / total if total else None,
        "failure_not_correct": counts["incorrect"] + counts["needs_review"],
        "failure_rate_not_correct": (
            (counts["incorrect"] + counts["needs_review"]) / total if total else None
        ),
        "accuracy_ci_low": low,
        "accuracy_ci_high": high,
        "accuracy_ci_low_pct": 100.0 * low if low is not None else None,
        "accuracy_ci_high_pct": 100.0 * high if high is not None else None,
        "confidence_level": confidence,
        "ci_method": "Wilson score interval",
    }


def summarize_conditions(
    records: Sequence[dict[str, Any]],
    confidence: float = 0.95,
) -> dict[str, dict[str, Any]]:
    return {
        condition: summarize_condition(records, condition, confidence)
        for condition in CONDITION_ORDER
    }


def summarize_domains(
    records: Sequence[dict[str, Any]],
    confidence: float = 0.95,
) -> dict[str, dict[str, dict[str, Any]]]:
    by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_domain[record["domain"]].append(record)
    domains = [domain for domain in DOMAINS if domain in by_domain]
    domains.extend(sorted(domain for domain in by_domain if domain not in domains))
    return {
        domain: summarize_conditions(by_domain[domain], confidence)
        for domain in domains
    }


def build_status_matrix(
    records: Sequence[dict[str, Any]],
) -> tuple[list[str], dict[str, dict[str, str]]]:
    """Return question ids and a question -> condition -> status mapping."""
    matrix: dict[str, dict[str, str]] = defaultdict(dict)
    for record in records:
        question_id = record["question_id"]
        condition = record["condition"]
        if condition in matrix[question_id]:
            raise ValueError(
                f"Duplicate record for question {question_id}, condition {condition}"
            )
        matrix[question_id][condition] = record["evaluation"]["status"]

    question_ids = sorted(matrix)
    missing: list[str] = []
    for question_id in question_ids:
        for condition in CONDITION_ORDER:
            if condition not in matrix[question_id]:
                missing.append(f"{question_id}:{condition}")
    if missing:
        raise ValueError("Incomplete condition matrix; missing " + ", ".join(missing[:20]))
    unknown = sorted(
        status
        for row in matrix.values()
        for status in row.values()
        if status not in STATUS_CODE
    )
    if unknown:
        raise ValueError(f"Unknown evaluation status values: {sorted(set(unknown))}")
    return question_ids, dict(matrix)


def pattern_for_row(row: dict[str, str]) -> str:
    return "".join(STATUS_CODE[row[condition]] for condition in CONDITION_ORDER)


def consistency_summary(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    question_ids, matrix = build_status_matrix(records)
    total = len(question_ids)
    pattern_counts = Counter(pattern_for_row(matrix[qid]) for qid in question_ids)
    patterns = [
        {
            "pattern": pattern,
            "a_b_c_d": " ".join(pattern),
            "count": count,
            "percentage": 100.0 * count / total if total else None,
        }
        for pattern, count in sorted(
            pattern_counts.items(), key=lambda item: (-item[1], item[0])
        )
    ]
    all_correct = pattern_counts.get("CCCC", 0)
    all_incorrect = pattern_counts.get("IIII", 0)
    all_needs_review = pattern_counts.get("RRRR", 0)
    consistent = all_correct + all_incorrect + all_needs_review
    pairwise: dict[str, dict[str, Any]] = {}
    for first, second in itertools.combinations(CONDITION_ORDER, 2):
        agree = sum(
            1
            for qid in question_ids
            if (matrix[qid][first] == "correct") == (matrix[qid][second] == "correct")
        )
        pairwise[f"{first}_vs_{second}"] = {
            "agree_count": agree,
            "n": total,
            "agreement": agree / total if total else None,
            "agreement_pct": 100.0 * agree / total if total else None,
        }
    return {
        "n_questions": total,
        "all_correct": all_correct,
        "all_correct_pct": 100.0 * all_correct / total if total else None,
        "all_strict_incorrect": all_incorrect,
        "all_strict_incorrect_pct": 100.0 * all_incorrect / total if total else None,
        "all_needs_review": all_needs_review,
        "consistent_outcome_count": consistent,
        "consistent_outcome_pct": 100.0 * consistent / total if total else None,
        "mixed_outcome_count": total - consistent,
        "mixed_outcome_pct": 100.0 * (total - consistent) / total if total else None,
        "distinct_patterns": len(pattern_counts),
        "patterns": patterns,
        "pairwise_strict_binary_agreement": pairwise,
        "note": (
            "Consistent outcome means all four conditions have the same status. "
            "Patterns use C=correct, I=strictly incorrect, R=needs_review in A,B,C,D order."
        ),
    }


def recovery_summary(
    records: Sequence[dict[str, Any]], confidence: float = 0.95
) -> dict[str, Any]:
    question_ids, matrix = build_status_matrix(records)
    total = len(question_ids)
    direct_correct = [qid for qid in question_ids if matrix[qid]["A"] == "correct"]
    direct_incorrect = [qid for qid in question_ids if matrix[qid]["A"] == "incorrect"]
    direct_review = [qid for qid in question_ids if matrix[qid]["A"] == "needs_review"]
    denominator = len(direct_incorrect)

    by_alternative: dict[str, dict[str, Any]] = {}
    recovered_by_condition: dict[str, list[str]] = {}
    for condition in ("B", "C", "D"):
        recovered = [qid for qid in direct_incorrect if matrix[qid][condition] == "correct"]
        low, high = wilson_interval(len(recovered), denominator, confidence)
        recovered_by_condition[condition] = recovered
        by_alternative[condition] = {
            "condition": condition,
            "condition_name": CONDITION_NAMES[condition],
            "numerator": len(recovered),
            "denominator": denominator,
            "rate": len(recovered) / denominator if denominator else None,
            "rate_pct": 100.0 * len(recovered) / denominator if denominator else None,
            "ci_low": low,
            "ci_high": high,
            "ci_method": "Wilson score interval",
            "question_ids": recovered,
        }

    any_recovered = [
        qid for qid in direct_incorrect if any(matrix[qid][c] == "correct" for c in ("B", "C", "D"))
    ]
    low, high = wilson_interval(len(any_recovered), denominator, confidence)
    not_recovered = [qid for qid in direct_incorrect if qid not in set(any_recovered)]
    return {
        "direct_correct_count": len(direct_correct),
        "direct_correct_ids": direct_correct,
        "direct_strict_incorrect_denominator": denominator,
        "direct_strict_incorrect_ids": direct_incorrect,
        "direct_needs_review_excluded": len(direct_review),
        "direct_needs_review_ids": direct_review,
        "denominator_definition": (
            "Questions with strict status 'incorrect' under condition A. "
            "Questions flagged needs_review under A are excluded from the denominator."
        ),
        "by_alternative": by_alternative,
        "recovered_ids_by_condition": recovered_by_condition,
        "any_alternative": {
            "numerator": len(any_recovered),
            "denominator": denominator,
            "rate": len(any_recovered) / denominator if denominator else None,
            "rate_pct": 100.0 * len(any_recovered) / denominator if denominator else None,
            "ci_low": low,
            "ci_high": high,
            "ci_method": "Wilson score interval",
            "question_ids": any_recovered,
        },
        "not_recovered": {
            "numerator": len(not_recovered),
            "denominator": denominator,
            "rate": len(not_recovered) / denominator if denominator else None,
            "question_ids": not_recovered,
        },
        "n_questions": total,
        "confidence_level": confidence,
        "caveat": (
            "Recovery is a behavioral observation, not proof that the fact is "
            "stored parametrically or represented internally."
        ),
    }


def failure_summary(
    records: Sequence[dict[str, Any]], confidence: float = 0.95
) -> dict[str, Any]:
    question_ids, matrix = build_status_matrix(records)
    total = len(question_ids)
    patterns = {qid: pattern_for_row(matrix[qid]) for qid in question_ids}
    all_incorrect_ids = [qid for qid in question_ids if patterns[qid] == "IIII"]
    all_not_correct_ids = [
        qid
        for qid in question_ids
        if all(matrix[qid][condition] != "correct" for condition in CONDITION_ORDER)
    ]
    any_review_ids = [
        qid
        for qid in question_ids
        if any(matrix[qid][condition] == "needs_review" for condition in CONDITION_ORDER)
    ]
    per_condition: dict[str, dict[str, Any]] = {}
    for condition in CONDITION_ORDER:
        incorrect = sum(1 for qid in question_ids if matrix[qid][condition] == "incorrect")
        review = sum(1 for qid in question_ids if matrix[qid][condition] == "needs_review")
        not_correct = incorrect + review
        low, high = wilson_interval(not_correct, total, confidence)
        per_condition[condition] = {
            "incorrect": incorrect,
            "needs_review": review,
            "not_correct": not_correct,
            "not_correct_rate": not_correct / total if total else None,
            "not_correct_rate_pct": 100.0 * not_correct / total if total else None,
            "ci_low": low,
            "ci_high": high,
        }
    return {
        "n_questions": total,
        "all_four_strict_incorrect": {
            "numerator": len(all_incorrect_ids),
            "denominator": total,
            "rate": len(all_incorrect_ids) / total if total else None,
            "rate_pct": 100.0 * len(all_incorrect_ids) / total if total else None,
            "question_ids": all_incorrect_ids,
        },
        "all_four_not_correct_including_needs_review": {
            "numerator": len(all_not_correct_ids),
            "denominator": total,
            "rate": len(all_not_correct_ids) / total if total else None,
            "rate_pct": 100.0 * len(all_not_correct_ids) / total if total else None,
            "question_ids": all_not_correct_ids,
        },
        "questions_with_any_needs_review": {
            "numerator": len(any_review_ids),
            "denominator": total,
            "rate": len(any_review_ids) / total if total else None,
            "question_ids": any_review_ids,
        },
        "per_condition_not_correct": per_condition,
        "definitions": {
            "all_four_strict_incorrect": "Status is 'incorrect' in A, B, C, and D.",
            "not_correct": "Status is 'incorrect' or 'needs_review'; needs_review is not counted as correct.",
        },
    }


def _strict_binary(status: str) -> int:
    return 1 if status == "correct" else 0


def mcnemar_exact(first_correct_second_incorrect: int, first_incorrect_second_correct: int) -> float:
    """Two-sided exact McNemar p-value via a binomial test on discordant pairs."""
    discordant = first_correct_second_incorrect + first_incorrect_second_correct
    if discordant == 0:
        return 1.0
    from scipy.stats import binomtest

    result = binomtest(
        first_correct_second_incorrect,
        n=discordant,
        p=0.5,
        alternative="two-sided",
    )
    return float(result.pvalue)


def _paired_counts(
    qids: Sequence[str],
    matrix: dict[str, dict[str, str]],
    first: str,
    second: str,
) -> dict[str, int]:
    n11 = n10 = n01 = n00 = 0
    for qid in qids:
        a = _strict_binary(matrix[qid][first])
        b = _strict_binary(matrix[qid][second])
        if a and b:
            n11 += 1
        elif a and not b:
            n10 += 1
        elif not a and b:
            n01 += 1
        else:
            n00 += 1
    return {"n11": n11, "n10": n10, "n01": n01, "n00": n00}


def paired_comparison(
    records: Sequence[dict[str, Any]],
    first: str,
    second: str,
    *,
    seed: int = 20261217,
    n_boot: int = 10000,
    confidence: float = 0.95,
) -> dict[str, Any]:
    question_ids, matrix = build_status_matrix(records)
    total = len(question_ids)
    first_binary = np.array(
        [_strict_binary(matrix[qid][first]) for qid in question_ids], dtype=float
    )
    second_binary = np.array(
        [_strict_binary(matrix[qid][second]) for qid in question_ids], dtype=float
    )
    counts = _paired_counts(question_ids, matrix, first, second)
    observed_diff = float(first_binary.mean() - second_binary.mean())
    rng = np.random.default_rng(seed)
    if total > 0:
        indices = rng.integers(0, total, size=(n_boot, total))
        boot_diffs = first_binary[indices].mean(axis=1) - second_binary[indices].mean(axis=1)
        alpha = 1.0 - confidence
        ci_low, ci_high = np.quantile(boot_diffs, [alpha / 2.0, 1.0 - alpha / 2.0])
        ci_low = float(ci_low)
        ci_high = float(ci_high)
    else:
        ci_low = ci_high = None
    p_value = mcnemar_exact(counts["n10"], counts["n01"])

    # Sensitivity analysis: exclude questions with needs_review in either condition.
    complete_qids = [
        qid
        for qid in question_ids
        if matrix[qid][first] != "needs_review" and matrix[qid][second] != "needs_review"
    ]
    complete_counts = _paired_counts(complete_qids, matrix, first, second)
    complete_p = mcnemar_exact(complete_counts["n10"], complete_counts["n01"])

    return {
        "first": first,
        "second": second,
        "comparison": f"{first}_vs_{second}",
        "n": total,
        "n11_both_correct": counts["n11"],
        "n10_first_correct_second_incorrect": counts["n10"],
        "n01_first_incorrect_second_correct": counts["n01"],
        "n00_both_incorrect": counts["n00"],
        "accuracy_first": float(first_binary.mean()) if total else None,
        "accuracy_second": float(second_binary.mean()) if total else None,
        "accuracy_difference_first_minus_second": observed_diff,
        "difference_ci_low": ci_low,
        "difference_ci_high": ci_high,
        "ci_method": (
            f"paired percentile bootstrap ({n_boot} resamples, seed={seed}, "
            f"confidence={confidence})"
        ),
        "mcnemar_exact_p": p_value,
        "mcnemar_primary_definition": (
            "Strict binary correctness with needs_review counted as non-correct; "
            "pairs discordant on strict correctness are tested against p=0.5."
        ),
        "complete_case_sensitivity_excluding_needs_review": {
            "n": len(complete_qids),
            "n11_both_correct": complete_counts["n11"],
            "n10_first_correct_second_incorrect": complete_counts["n10"],
            "n01_first_incorrect_second_correct": complete_counts["n01"],
            "n00_both_incorrect": complete_counts["n00"],
            "mcnemar_exact_p": complete_p,
        },
        "assumptions": [
            "The same questions are paired across conditions.",
            "Under the null hypothesis of exchangeability, discordant pairs are equally likely to favor either condition.",
            "Questions are treated as independent; they are a curated, non-random sample.",
            "Needs-review outputs are counted as non-correct in the primary analysis.",
        ],
    }


def holm_adjust(p_values: dict[str, float]) -> dict[str, dict[str, float]]:
    """Holm-Bonferroni step-down adjustment for a family of p-values."""
    items = sorted(p_values.items(), key=lambda item: item[1])
    total = len(items)
    adjusted: dict[str, dict[str, float]] = {}
    running_max = 0.0
    for rank, (key, p_value) in enumerate(items, start=1):
        raw_adjusted = min(1.0, p_value * (total - rank + 1))
        running_max = max(running_max, raw_adjusted)
        adjusted[key] = {
            "p_value": float(p_value),
            "p_adjusted_holm": float(running_max),
            "rank": rank,
        }
    return adjusted


def paired_comparisons(
    records: Sequence[dict[str, Any]],
    *,
    seed: int = 20261217,
    n_boot: int = 10000,
    confidence: float = 0.95,
) -> dict[str, Any]:
    comparisons: dict[str, dict[str, Any]] = {}
    for first, second in itertools.combinations(CONDITION_ORDER, 2):
        comparison = paired_comparison(
            records,
            first,
            second,
            seed=seed,
            n_boot=n_boot,
            confidence=confidence,
        )
        comparisons[comparison["comparison"]] = comparison
    adjusted = holm_adjust(
        {key: value["mcnemar_exact_p"] for key, value in comparisons.items()}
    )
    for key, value in adjusted.items():
        comparisons[key].update(value)
        comparisons[key]["significant_holm_0_05"] = value["p_adjusted_holm"] < 0.05
    return {
        "family_size": len(comparisons),
        "family": "All six pairwise condition comparisons",
        "multiplicity_correction": "Holm-Bonferroni step-down",
        "comparisons": comparisons,
        "note": (
            "P-values are exploratory and are not adjusted for the many other "
            "analytic choices in this pilot. Small sample size limits precision."
        ),
    }


def _plotting():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_accuracy_by_condition(
    condition_summary: dict[str, dict[str, Any]], output_path: str | Path
) -> None:
    plt = _plotting()
    conditions = list(CONDITION_ORDER)
    accuracies = [100.0 * condition_summary[c]["accuracy"] for c in conditions]
    lower = [
        max(0.0, 100.0 * (condition_summary[c]["accuracy"] - condition_summary[c]["accuracy_ci_low"]))
        for c in conditions
    ]
    upper = [
        max(0.0, 100.0 * (condition_summary[c]["accuracy_ci_high"] - condition_summary[c]["accuracy"]))
        for c in conditions
    ]
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    bars = ax.bar(
        conditions,
        accuracies,
        color=[CONDITION_COLORS[c] for c in conditions],
        width=0.62,
        yerr=[lower, upper],
        capsize=5,
        error_kw={"ecolor": "#333333", "lw": 1.2},
    )
    for bar, condition, accuracy in zip(bars, conditions, accuracies):
        summary = condition_summary[condition]
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            min(99.0, accuracy + 4.5),
            f"{summary['correct']}/{summary['n']}\n({accuracy:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylim(0, 108)
    ax.set_ylabel("Accuracy (%)")
    ax.set_xlabel("Condition")
    ax.set_title("Accuracy by condition (95% Wilson CI)")
    ax.set_xticks(range(len(conditions)))
    ax.set_xticklabels([CONDITION_LABELS[c] for c in conditions])
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    fig.text(
        0.01,
        0.01,
        "Accuracy counts needs_review as non-correct; labels show correct/n.",
        fontsize=8,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_accuracy_by_domain(
    domain_summary: dict[str, dict[str, dict[str, Any]]], output_path: str | Path
) -> None:
    plt = _plotting()
    domains = list(domain_summary)
    conditions = list(CONDITION_ORDER)
    x = np.arange(len(domains))
    width = 0.2
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    for offset, condition in enumerate(conditions):
        values = [
            100.0 * domain_summary[domain][condition]["accuracy"] for domain in domains
        ]
        positions = x + (offset - 1.5) * width
        bars = ax.bar(
            positions,
            values,
            width=width,
            label=CONDITION_LABELS[condition],
            color=CONDITION_COLORS[condition],
        )
        for bar, domain, value in zip(bars, domains, values):
            summary = domain_summary[domain][condition]
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                min(102.0, value + 1.8),
                f"{summary['correct']}/{summary['n']}",
                ha="center",
                va="bottom",
                fontsize=7,
                rotation=90,
            )
    ax.set_ylim(0, 116)
    ax.set_ylabel("Accuracy (%)")
    ax.set_xlabel("Domain")
    ax.set_title("Accuracy by domain and condition")
    ax.set_xticks(x)
    ax.set_xticklabels([DOMAIN_LABELS.get(domain, domain) for domain in domains])
    ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=False)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_response_patterns(consistency: dict[str, Any], output_path: str | Path) -> None:
    plt = _plotting()
    patterns = consistency["patterns"][:16]
    labels = [f"{item['a_b_c_d']}  ({item['pattern']})" for item in patterns][::-1]
    counts = [item["count"] for item in patterns][::-1]
    colors = []
    for pattern in [item["pattern"] for item in patterns][::-1]:
        if pattern == "CCCC":
            colors.append("#2E7D32")
        elif pattern == "IIII":
            colors.append("#B71C1C")
        elif "R" in pattern:
            colors.append("#EF6C00")
        else:
            colors.append("#607D8B")
    fig, ax = plt.subplots(figsize=(9.2, max(3.8, 0.38 * len(patterns) + 1.6)))
    bars = ax.barh(labels, counts, color=colors, height=0.68)
    for bar, count in zip(bars, counts):
        ax.text(bar.get_width() + max(counts) * 0.015, bar.get_y() + bar.get_height() / 2.0,
                str(count), va="center", ha="left", fontsize=9)
    ax.set_xlim(0, max(counts) + max(1, int(0.15 * max(counts))))
    ax.set_xlabel("Number of questions")
    ax.set_title("Response patterns across conditions A B C D (top patterns)")
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    fig.text(
        0.01,
        0.01,
        "C = correct, I = strictly incorrect, R = needs_review. Order: A Direct QA, B Paraphrase, C Cloze, D Multiple choice.",
        fontsize=8,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_recovery(recovery: dict[str, Any], output_path: str | Path) -> None:
    plt = _plotting()
    denominator = recovery["direct_strict_incorrect_denominator"]
    rows = [
        ("Any of B/C/D", recovery["any_alternative"]["numerator"]),
        ("B Paraphrase", recovery["by_alternative"]["B"]["numerator"]),
        ("C Cloze", recovery["by_alternative"]["C"]["numerator"]),
        ("D Multiple choice", recovery["by_alternative"]["D"]["numerator"]),
        ("None", recovery["not_recovered"]["numerator"]),
    ]
    labels = [row[0] for row in rows]
    counts = [row[1] for row in rows]
    percentages = [100.0 * count / denominator if denominator else 0.0 for count in counts]
    colors = ["#2E7D32", CONDITION_COLORS["B"], CONDITION_COLORS["C"], CONDITION_COLORS["D"], "#9E9E9E"]
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    bars = ax.bar(labels, percentages, color=colors, width=0.62)
    for bar, count, percentage in zip(bars, counts, percentages):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            min(102.0, percentage + 2.0),
            f"{count}/{denominator}\n({percentage:.1f}%)" if denominator else "0/0",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylim(0, 112)
    ax.set_ylabel("Share of direct-QA failures (%)")
    ax.set_title("Recovery among questions strictly incorrect under condition A")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    if denominator == 0:
        ax.text(
            0.5,
            0.5,
            "No questions were strictly incorrect under A; recovery is undefined.",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=10,
        )
    fig.text(
        0.01,
        0.01,
        f"Denominator = {denominator} questions with strict status 'incorrect' under A; categories overlap except 'None'.",
        fontsize=8,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_per_item_csv(
    records: Sequence[dict[str, Any]], output_path: str | Path
) -> None:
    question_ids, matrix = build_status_matrix(records)
    by_question_condition: dict[tuple[str, str], dict[str, Any]] = {}
    domain_by_question: dict[str, str] = {}
    for record in records:
        by_question_condition[(record["question_id"], record["condition"])] = record
        domain_by_question[record["question_id"]] = record["domain"]

    fieldnames = ["question_id", "domain"]
    for condition in CONDITION_ORDER:
        fieldnames.extend(
            [
                f"{condition}_status",
                f"{condition}_parsed_answer",
                f"{condition}_reason",
            ]
        )
    fieldnames.extend(["pattern", "a_b_c_d", "recovered_any_from_a_failure"])

    direct_incorrect = {qid for qid in question_ids if matrix[qid]["A"] == "incorrect"}
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for qid in question_ids:
            row: dict[str, Any] = {
                "question_id": qid,
                "domain": domain_by_question[qid],
            }
            for condition in CONDITION_ORDER:
                record = by_question_condition[(qid, condition)]
                evaluation = record["evaluation"]
                row[f"{condition}_status"] = evaluation["status"]
                row[f"{condition}_parsed_answer"] = evaluation.get("parsed_answer") or ""
                row[f"{condition}_reason"] = evaluation.get("reason") or ""
            pattern = pattern_for_row(matrix[qid])
            row["pattern"] = pattern
            row["a_b_c_d"] = " ".join(pattern)
            row["recovered_any_from_a_failure"] = (
                qid in direct_incorrect
                and any(matrix[qid][c] == "correct" for c in ("B", "C", "D"))
            )
            writer.writerow(row)


def run_analysis(
    records: Sequence[dict[str, Any]],
    output_dir: str | Path,
    *,
    run_name: str,
    seed: int = 20261217,
    n_boot: int = 10000,
    confidence: float = 0.95,
    make_figures: bool = True,
) -> dict[str, Any]:
    """Compute all metrics, write JSON/CSV outputs and figures."""
    output_path = Path(output_dir)
    metrics_dir = output_path / "metrics"
    figures_dir = output_path / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    question_ids, _ = build_status_matrix(records)
    condition_summary = summarize_conditions(records, confidence)
    domain_summary = summarize_domains(records, confidence)
    consistency = consistency_summary(records)
    recovery = recovery_summary(records, confidence)
    failures = failure_summary(records, confidence)
    paired = paired_comparisons(
        records, seed=seed, n_boot=n_boot, confidence=confidence
    )

    summary: dict[str, Any] = {
        "run_name": run_name,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_questions": len(question_ids),
        "conditions": list(CONDITION_ORDER),
        "condition_names": CONDITION_NAMES,
        "overall": condition_summary,
        "per_domain": domain_summary,
        "consistency": consistency,
        "recovery": recovery,
        "failure": failures,
        "paired_comparisons": paired,
        "analysis_settings": {
            "seed": seed,
            "bootstrap_resamples": n_boot,
            "confidence_level": confidence,
            "strict_accuracy_definition": (
                "correct / (correct + incorrect + needs_review); needs_review is not counted as correct."
            ),
        },
    }
    summary_path = metrics_dir / f"{run_name}_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    per_item_path = metrics_dir / f"{run_name}_per_item.csv"
    write_per_item_csv(records, per_item_path)

    figure_paths: dict[str, str] = {}
    if make_figures:
        figure_paths = {
            "accuracy_by_condition": str(figures_dir / f"{run_name}_accuracy_by_condition.png"),
            "accuracy_by_domain": str(figures_dir / f"{run_name}_accuracy_by_domain.png"),
            "response_patterns": str(figures_dir / f"{run_name}_response_patterns.png"),
            "recovery": str(figures_dir / f"{run_name}_recovery.png"),
        }
        plot_accuracy_by_condition(condition_summary, figure_paths["accuracy_by_condition"])
        plot_accuracy_by_domain(domain_summary, figure_paths["accuracy_by_domain"])
        plot_response_patterns(consistency, figure_paths["response_patterns"])
        plot_recovery(recovery, figure_paths["recovery"])

    summary["output_files"] = {
        "summary_json": str(summary_path),
        "per_item_csv": str(per_item_path),
        "figures": figure_paths,
    }
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    return summary
