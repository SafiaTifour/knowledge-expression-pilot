"""Prompt construction for the four experimental conditions.

Conditions:
  A: direct question answering
  B: semantically equivalent paraphrased question
  C: cloze completion
  D: four-option multiple-choice recognition

A and B deliberately share the same system instruction so that the only
manipulated difference between them is the wording of the question.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Any

from .dataset import CLOZE_BLANK, Question

CONDITION_ORDER = ("A", "B", "C", "D")
CONDITION_NAMES = {
    "A": "direct_qa",
    "B": "paraphrase_qa",
    "C": "cloze",
    "D": "multiple_choice",
}
OPTION_LETTERS = ("A", "B", "C", "D")

SYSTEM_QA = "Answer the question with a short, direct answer. Do not explain."
SYSTEM_CLOZE = (
    "Complete the sentence with the missing word or phrase. "
    "Reply with only the missing text. Do not explain."
)
SYSTEM_MC = (
    "Choose the single best answer. "
    "Reply with only the letter of the correct option. Do not explain."
)
SYSTEM_PROMPTS = {
    "A": SYSTEM_QA,
    "B": SYSTEM_QA,
    "C": SYSTEM_CLOZE,
    "D": SYSTEM_MC,
}


@dataclass(frozen=True)
class PromptSpec:
    question_id: str
    condition: str
    condition_name: str
    messages: tuple[dict[str, str], ...]
    system_prompt: str
    user_prompt: str
    option_order: tuple[str, ...] = ()
    correct_option_index: int | None = None
    correct_option_letter: str | None = None
    shuffle_seed: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "question_id": self.question_id,
            "condition": self.condition,
            "condition_name": self.condition_name,
            "messages": [dict(message) for message in self.messages],
            "system_prompt": self.system_prompt,
            "user_prompt": self.user_prompt,
            "option_order": list(self.option_order),
            "correct_option_index": self.correct_option_index,
            "correct_option_letter": self.correct_option_letter,
            "shuffle_seed": self.shuffle_seed,
        }


def deterministic_shuffle_seed(seed: int, question_id: str, condition: str = "D") -> int:
    """Derive a stable per-question shuffle seed from the run seed."""
    material = f"{seed}:{condition}:{question_id}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big")


def ordered_mc_options(
    question: Question, seed: int
) -> tuple[tuple[str, ...], int, int]:
    """Return (shuffled options, correct index, shuffle seed)."""
    options = [question.answer, *question.distractors]
    shuffle_seed = deterministic_shuffle_seed(seed, question.id)
    shuffled = list(options)
    random.Random(shuffle_seed).shuffle(shuffled)
    correct_index = shuffled.index(question.answer)
    return tuple(shuffled), correct_index, shuffle_seed


def build_prompt(question: Question, condition: str, seed: int) -> PromptSpec:
    """Build the exact chat messages for one question under one condition."""
    if condition not in CONDITION_ORDER:
        raise ValueError(f"Unknown condition '{condition}'; expected one of {CONDITION_ORDER}")

    if condition == "A":
        user_prompt = question.direct_question
        option_order: tuple[str, ...] = ()
        correct_index = None
        correct_letter = None
        shuffle_seed = None
    elif condition == "B":
        user_prompt = question.paraphrase_question
        option_order = ()
        correct_index = None
        correct_letter = None
        shuffle_seed = None
    elif condition == "C":
        user_prompt = question.cloze_statement
        option_order = ()
        correct_index = None
        correct_letter = None
        shuffle_seed = None
    else:
        option_order, correct_index, shuffle_seed = ordered_mc_options(question, seed)
        option_lines = [
            f"{letter}. {option}"
            for letter, option in zip(OPTION_LETTERS, option_order)
        ]
        user_prompt = question.direct_question + "\n\n" + "\n".join(option_lines)
        correct_letter = OPTION_LETTERS[correct_index]

    system_prompt = SYSTEM_PROMPTS[condition]
    messages = (
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    )
    return PromptSpec(
        question_id=question.id,
        condition=condition,
        condition_name=CONDITION_NAMES[condition],
        messages=messages,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        option_order=option_order,
        correct_option_index=correct_index,
        correct_option_letter=correct_letter,
        shuffle_seed=shuffle_seed,
    )


def build_all_prompts(question: Question, seed: int) -> dict[str, PromptSpec]:
    return {
        condition: build_prompt(question, condition, seed)
        for condition in CONDITION_ORDER
    }


def cloze_blank_count(question: Question) -> int:
    return question.cloze_statement.count(CLOZE_BLANK)
