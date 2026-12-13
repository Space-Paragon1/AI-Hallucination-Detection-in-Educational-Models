"""Inter-annotator agreement for nominal labels.

Krippendorff's alpha handles any number of annotators and items that only some of them labelled; Cohen's
kappa is reported for each pair of annotators. Both correct raw agreement for the agreement expected by
chance, which matters here: if most answers are correct, two teachers who never look agree often.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Sequence
from itertools import combinations, permutations


def krippendorff_alpha(units: Sequence[Sequence[Hashable]]) -> float | None:
    """Nominal alpha. ``units`` holds the values given to each item (missing values left out).

    Items with fewer than two values cannot show (dis)agreement and are ignored. None when there is no
    pairable item or every value is the same (agreement expected by chance is then total).
    """
    coincidence: Counter = Counter()
    for values in units:
        m = len(values)
        if m < 2:
            continue
        for a, b in permutations(range(m), 2):
            coincidence[(values[a], values[b])] += 1 / (m - 1)
    totals: Counter = Counter()
    for (c, _), w in coincidence.items():
        totals[c] += w
    n = sum(totals.values())
    if n <= 1:
        return None
    observed = sum(w for (c, k), w in coincidence.items() if c != k) / n
    expected = sum(totals[c] * totals[k] for c, k in permutations(totals, 2)) / (n * (n - 1))
    if expected == 0:
        return None
    return 1 - observed / expected


def cohen_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> float | None:
    if len(a) != len(b):
        raise ValueError("both annotators must label the same items")
    n = len(a)
    if n == 0:
        return None
    p_o = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    p_e = sum(ca[c] * cb[c] for c in ca) / (n * n)
    if p_e == 1:
        return None
    return (p_o - p_e) / (1 - p_e)


def pairwise(labels: dict[str, dict[str, Hashable]], min_shared: int = 1) -> list[dict]:
    """Cohen's kappa and raw agreement for every pair of annotators. ``labels``: annotator -> item -> value."""
    out = []
    for x, y in combinations(sorted(labels), 2):
        shared = sorted(set(labels[x]) & set(labels[y]))
        if len(shared) < min_shared:
            continue
        a = [labels[x][i] for i in shared]
        b = [labels[y][i] for i in shared]
        out.append({"pair": (x, y), "n": len(shared), "agreement": sum(p == q for p, q in zip(a, b, strict=True)) / len(shared),
                    "kappa": cohen_kappa(a, b)})
    return out


def percent_agreement(units: Sequence[Sequence[Hashable]]) -> float | None:
    """Share of agreeing pairs among all pairs of labels on the same item."""
    agree = total = 0
    for values in units:
        for p, q in combinations(values, 2):
            total += 1
            agree += p == q
    return agree / total if total else None
