"""Plain "log" has two readings: base 10 (school algebra, calculators) and base e (calculus, many
university texts). Nothing in "log(100)" says which one is meant, so both are tried.

``readings`` rewrites the question and answer once per reading: "ln" for base e, "lg" for base 10 (the
parser knows both). A logarithm with a written base (``log_2 8``, ``log2(8)``, ``log(8, 2)``) is never
touched. ``core/analysis.py`` and ``core/streaming.py`` report an error only if it is one in every reading.
"""

from __future__ import annotations

import re

NATURAL, COMMON = "natural", "common"

_PLAIN_LOG = re.compile(
    r"(?<![A-Za-z])log(?!"
    r"[A-Za-z]{2,}|s\b"  # logarithm, logic, logs
    r"|\s*[_₀-₉]"  # log_2, log₂
    r"|\d+(?:\.\d+)?(?:\s*\(|\s+\d)"  # log2(8), log3 81
    r"|\s*(?:\\left)?\s*\([^()]*,(?!\d{3}(?!\d)))"  # log(8, 2), but not log(1,000)
)
_SAYS_NATURAL = re.compile(r"\bnatural\s+log|\blog\w*\s+(?:is|denotes|means)\s+(?:the\s+)?(?:natural|base[- ]e\b)", re.I)
_SAYS_COMMON = re.compile(r"\bcommon\s+log|\bbase[- ](?:10|ten)\b", re.I)
_LN_OVER_LN10 = re.compile(r"ln\(([^()]*)\)/ln\(10\)")


def has_plain_log(text: str) -> bool:
    return bool(_PLAIN_LOG.search(text))


def readings(question: str, answer: str) -> dict[str, tuple[str, str]]:
    """reading -> (question, answer) with every plain "log" made explicit; empty if there is none."""
    if not (has_plain_log(question) or has_plain_log(answer)):
        return {}
    names = {NATURAL: "ln", COMMON: "lg"}
    if _SAYS_NATURAL.search(question):
        del names[COMMON]
    elif _SAYS_COMMON.search(question):
        del names[NATURAL]
    return {r: (_PLAIN_LOG.sub(f, question), _PLAIN_LOG.sub(f, answer)) for r, f in names.items()}


def shown(text: str | None) -> str | None:
    """Text of a base-10 reading as the student wrote it: "lg" back to "log", ln(5)/ln(10) as log(5)."""
    if text is None:
        return None
    return re.sub(r"(?<![A-Za-z])lg(?![A-Za-z])", "log", _LN_OVER_LN10.sub(r"log(\1)", text))


__all__ = ["COMMON", "NATURAL", "has_plain_log", "readings", "shown"]
