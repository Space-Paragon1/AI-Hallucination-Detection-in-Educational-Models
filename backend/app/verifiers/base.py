"""Structured verification results shared by every verifier."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

Status = Literal["pass", "fail", "warn", "inconclusive"]

PASS: Status = "pass"
FAIL: Status = "fail"
WARN: Status = "warn"
INCONCLUSIVE: Status = "inconclusive"


@dataclass
class Check:
    """One piece of evidence about an answer.

    ``name`` is one of:
      ``final_answer``  the claimed final result vs. the computed ground truth (decisive)
      ``step``          a transformation between two consecutive steps
      ``arithmetic``    a purely numeric claim such as ``12 / 2 = 5``
      ``constant``      a missing constant of integration (pedagogical, non-decisive)
      ``hedging``       an approximate claim where an exact answer is expected
    """

    name: str
    status: Status
    message: str
    step: int | None = None
    expected: str | None = None
    observed: str | None = None

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v is not None}
