"""Surface-level signals from the answer text.

These complement the symbolic verifiers: they carry information when verification is
inconclusive (unsupported notation, missing final answer), e.g. hedging, self-corrections,
or answers that skip the work entirely.
"""

from __future__ import annotations

import math
import re

from backend.app.symbolic.extract import split_steps
from backend.app.symbolic.normalize import normalize_text

_HEDGES = re.compile(
    r"\b(?:maybe|might|possibly|perhaps|i\s+think|i\s+believe|not\s+(?:sure|certain)|probably|"
    r"likely|could\s+be|seems?\s+(?:like|to)|unclear|uncertain|guess|roughly|approximately|"
    r"close\s+to|about)\b",
    re.I,
)
_CONFIDENT = re.compile(
    r"\b(?:definitely|clearly|obviously|certainly|without\s+a\s+doubt|must\s+be|guaranteed|"
    r"absolutely|of\s+course|always|trivially|simply)\b",
    re.I,
)
_SELF_CORRECTION = re.compile(r"\b(?:wait|actually|oops|let\s+me\s+re-?(?:check|do|try)|correction|mistake)\b", re.I)
_CHECK = re.compile(r"\b(?:check|verify|verification|plug(?:ging)?\s+(?:it\s+)?back)\b", re.I)
_FINAL_MARKER = re.compile(r"\\boxed|\bfinal\s+answer\b|\banswer\s*(?:is|:)|\btherefore\b|\bthus\b", re.I)
_NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")


def text_features(question: str, answer: str) -> dict[str, float]:
    norm = normalize_text(answer)
    steps = split_steps(norm)
    q_numbers = set(_NUMBER.findall(normalize_text(question)))
    a_numbers = _NUMBER.findall(norm)
    novel = [n for n in a_numbers if n not in q_numbers]
    return {
        "hedge_count": float(min(len(_HEDGES.findall(answer)), 5)),
        "confident_count": float(min(len(_CONFIDENT.findall(answer)), 5)),
        "self_correction": float(bool(_SELF_CORRECTION.search(answer))),
        "mentions_check": float(bool(_CHECK.search(answer))),
        "has_final_marker": float(bool(_FINAL_MARKER.search(answer))),
        "n_steps_log": math.log1p(len(steps)),
        "answer_len_log": math.log1p(len(answer)),
        "relation_count_log": math.log1p(norm.count("=")),
        "novel_number_frac": (len(novel) / len(a_numbers)) if a_numbers else 0.0,
    }
