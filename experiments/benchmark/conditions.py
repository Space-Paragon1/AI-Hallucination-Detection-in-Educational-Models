"""Systems of inequalities and integer conditions (v1.5 family set): an evaluation set for the system
reading of ``backend/app/verifiers/inequality.py`` and the integer conditions of ``backend/app/symbolic/value.py``.

HG-Bench and the other sets are not changed. Four families, each with the errors students and tutor
models make on them:

- ``ineq_system``: two linear inequalities in one unknown, one of them sometimes compound. Errors: the
  solution of one inequality only, the union instead of the intersection, a sign not reversed when
  dividing by a negative number, an endpoint included or excluded wrongly.
- ``int_extreme``: the smallest / largest (positive, negative) integer satisfying a linear or
  absolute-value inequality. Errors: the boundary of a strict inequality taken as the answer, rounding
  the wrong way, a sign not reversed.
- ``int_count``: how many (positive) integers satisfy a compound, absolute-value or quadratic
  inequality. Errors: the endpoints of a strict inequality counted, b - a instead of b - a + 1.
- ``int_sum``: the sum of the integers satisfying such an inequality. Errors: the endpoints added, only
  the positive integers added.

Every family also has the severity-1 error (an invalid step, right final answer) and the severity-2
error (right work, wrong final statement). The ground truth is computed by enumerating integers and by
interval arithmetic written here, independently of the verifier.

Run: ``python -m experiments.benchmark.conditions`` (deterministic for a given --seed).
"""

from __future__ import annotations

import argparse
import math
import random
from fractions import Fraction
from pathlib import Path

from experiments.benchmark.families import Instance, Solution, Step
from experiments.benchmark.trig import _examples as trig_examples
from experiments.benchmark.trig import write

OUT_DIR = Path("data/conditions")
VARS = ["x", "x", "x", "n", "y"]
FLIP = {"<": ">", ">": "<", "<=": ">=", ">=": "<="}
SHOW = {"<": "<", ">": ">", "<=": "≤", ">=": "≥"}


def num(v: Fraction) -> str:
    return str(v.numerator) if v.denominator == 1 else f"{v.numerator}/{v.denominator}"


def lin(a: int, b: int, v: str) -> str:
    """a v + b as written: 2x - 3, -x + 4, x."""
    head = v if a == 1 else f"-{v}" if a == -1 else f"{a}{v}"
    return head if b == 0 else f"{head} {'+' if b > 0 else '-'} {abs(b)}"


def holds(x: Fraction, op: str, c: Fraction) -> bool:
    return {"<": x < c, ">": x > c, "<=": x <= c, ">=": x >= c}[op]


class Ray:
    """{x : x op c}: the solution of one linear inequality."""

    def __init__(self, op: str, c: Fraction):
        self.op, self.c = op, c

    def text(self, v: str) -> str:
        return f"{v} {SHOW[self.op]} {num(self.c)}"


def solve_linear(a: int, b: int, op: str, c: int) -> Ray:
    """a x + b op c."""
    bound = Fraction(c - b, a)
    return Ray(op if a > 0 else FLIP[op], bound)


def interval_of(rays: list[Ray]) -> tuple[Fraction | None, bool, Fraction | None, bool] | None:
    """Intersection of rays as (lo, lo_closed, hi, hi_closed); None if empty."""
    lo, lo_c, hi, hi_c = None, False, None, False
    for r in rays:
        if r.op in (">", ">="):
            closed = r.op == ">="
            if lo is None or r.c > lo or (r.c == lo and not closed):
                lo, lo_c = r.c, closed
        else:
            closed = r.op == "<="
            if hi is None or r.c < hi or (r.c == hi and not closed):
                hi, hi_c = r.c, closed
    if lo is not None and hi is not None and (lo > hi or (lo == hi and not (lo_c and hi_c))):
        return None
    return lo, lo_c, hi, hi_c


def interval_text(iv, v: str, rng: random.Random) -> str:
    if iv is None:
        return "no solution"
    lo, lo_c, hi, hi_c = iv
    form = rng.choice(["chain", "chain", "interval"])
    if lo is not None and hi is not None:
        if lo == hi:
            return f"{v} = {num(lo)}"
        if form == "interval":
            return f"{'[' if lo_c else '('}{num(lo)}, {num(hi)}{']' if hi_c else ')'}"
        return f"{num(lo)} {'≤' if lo_c else '<'} {v} {'≤' if hi_c else '<'} {num(hi)}"
    if lo is not None:
        return f"[{num(lo)}, ∞)" if form == "interval" and lo_c else f"({num(lo)}, ∞)" if form == "interval" else f"{v} {'≥' if lo_c else '>'} {num(lo)}"
    return f"(-∞, {num(hi)}]" if form == "interval" and hi_c else f"(-∞, {num(hi)})" if form == "interval" else f"{v} {'≤' if hi_c else '<'} {num(hi)}"


def integers_in(iv, lo_cap: int | None = None, hi_cap: int | None = None) -> list[int] | None:
    """The integers of an interval (with optional caps from a sign condition); None if infinite."""
    if iv is None:
        return []
    lo, lo_c, hi, hi_c = iv
    a = None if lo is None else (math.ceil(lo) if lo_c or lo.denominator != 1 else int(lo) + 1)
    b = None if hi is None else (math.floor(hi) if hi_c or hi.denominator != 1 else int(hi) - 1)
    if lo_cap is not None:
        a = lo_cap if a is None else max(a, lo_cap)
    if hi_cap is not None:
        b = hi_cap if b is None else min(b, hi_cap)
    if a is None or b is None:
        return None
    return list(range(a, b + 1))


def extreme_int(iv, cap: tuple[int | None, int | None], want: str) -> int | None:
    """The smallest or largest integer of an interval with a sign condition; None if there is none."""
    if iv is None:
        return None
    lo, lo_c, hi, hi_c = iv
    a = None if lo is None else (math.ceil(lo) if lo_c or lo.denominator != 1 else int(lo) + 1)
    b = None if hi is None else (math.floor(hi) if hi_c or hi.denominator != 1 else int(hi) - 1)
    if cap[0] is not None:
        a = cap[0] if a is None else max(a, cap[0])
    if cap[1] is not None:
        b = cap[1] if b is None else min(b, cap[1])
    if a is not None and b is not None and a > b:
        return None
    return a if want == "smallest" else b


# ---------------------------------------------------------------------------
# One inequality with its steps
# ---------------------------------------------------------------------------


def linear_inequality(rng: random.Random, v: str, negative: bool | None = None) -> tuple[str, list[str], Ray, tuple]:
    """a x + b op c with a solution bound that is an integer or a simple fraction."""
    a = rng.choice([-4, -3, -2, -1, 2, 3, 4, 5]) if negative is None else rng.choice([-4, -3, -2]) if negative else rng.choice([2, 3, 4, 5])
    bound = rng.randint(-8, 9) if rng.random() < 0.7 else Fraction(rng.randint(-15, 15), abs(a))
    b = rng.randint(-9, 9)
    c = a * bound + b
    if Fraction(c).denominator != 1:
        bound = Fraction(round(bound))
        c = a * bound + b
    op = rng.choice(["<", ">", "<=", ">="])
    text = f"{lin(a, b, v)} {SHOW[op]} {num(Fraction(c))}"
    ray = solve_linear(a, b, op, int(c))
    steps = []
    if b:
        steps.append(f"{a if a not in (1, -1) else '-' if a == -1 else ''}{v} {SHOW[op]} {num(Fraction(c - b))}")
    steps.append(ray.text(v))
    return text, steps, ray, (a, b, op, int(c))


def absolute_inequality(rng: random.Random, v: str) -> tuple[str, list[str], tuple, bool]:
    """|x - h| < r (inside, an interval) or |x - h| > r is not used: integers would be infinite."""
    h = rng.randint(-6, 6)
    r = rng.choice([1, 2, 3, 4, 5, 6]) + (Fraction(1, 2) if rng.random() < 0.3 else 0)
    op = rng.choice(["<", "<="])
    inner = f"{v} - {h}" if h > 0 else f"{v} + {-h}" if h < 0 else v
    text = f"|{inner}| {SHOW[op]} {num(Fraction(r))}"
    lo, hi = h - Fraction(r), h + Fraction(r)
    closed = op == "<="
    steps = [f"{num(-Fraction(r))} {SHOW[op]} {inner} {SHOW[op]} {num(Fraction(r))}", f"{num(lo)} {SHOW[op]} {v} {SHOW[op]} {num(hi)}"]
    return text, steps, (lo, closed, hi, closed), closed


def compound_inequality(rng: random.Random, v: str) -> tuple[str, list[str], tuple, bool]:
    """c1 < a x + b < c2 with a > 0."""
    a = rng.choice([1, 2, 3])
    b = rng.randint(-6, 6)
    lo, hi = sorted(rng.sample(range(-8, 10), 2))
    op_lo, op_hi = rng.choice(["<", "<="]), rng.choice(["<", "<="])
    c1, c2 = a * lo + b, a * hi + b
    text = f"{c1} {SHOW[op_lo]} {lin(a, b, v)} {SHOW[op_hi]} {c2}"
    steps = []
    if b:
        steps.append(f"{c1 - b} {SHOW[op_lo]} {lin(a, 0, v)} {SHOW[op_hi]} {c2 - b}")
    steps.append(f"{lo} {SHOW[op_lo]} {v} {SHOW[op_hi]} {hi}")
    return text, steps, (Fraction(lo), op_lo == "<=", Fraction(hi), op_hi == "<="), op_lo == "<" or op_hi == "<"


def quadratic_inequality(rng: random.Random, v: str) -> tuple[str, list[str], tuple, bool]:
    """(x - p)(x - q) < 0 expanded: the integers strictly (or not) between the roots."""
    p, q = sorted(rng.sample(range(-6, 8), 2))
    op = rng.choice(["<", "<="])
    s, prod = -(p + q), p * q
    mid = f" {'+' if s > 0 else '-'} {abs(s)}{v}" if s else ""
    mid = mid.replace(f" 1{v}", f" {v}")
    tail = f" {'+' if prod > 0 else '-'} {abs(prod)}" if prod else ""
    text = f"{v}^2{mid}{tail} {SHOW[op]} 0"
    steps = [f"({v} - {p})({v} - {q}) {SHOW[op]} 0".replace("- -", "+ "), f"{p} {SHOW[op]} {v} {SHOW[op]} {q}"]
    return text, steps, (Fraction(p), op == "<=", Fraction(q), op == "<="), op == "<"


# ---------------------------------------------------------------------------
# Families
# ---------------------------------------------------------------------------


def _sol(steps: list[str], final: str, descs: list[str] | None = None) -> Solution:
    descs = descs or ["Solve" for _ in steps]
    return Solution([Step(d, m) for d, m in zip(descs, steps, strict=True)], final, final)


def ineq_system(rng: random.Random) -> Instance | None:
    v = rng.choice(VARS)
    t1, s1, r1, p1 = linear_inequality(rng, v, negative=rng.random() < 0.4)
    t2, s2, r2, _ = linear_inequality(rng, v)
    if {r1.op[0], r2.op[0]} != {"<", ">"} and rng.random() < 0.8:
        return None  # mostly bounded systems
    truth = interval_of([r1, r2])
    if truth is None and rng.random() < 0.7:
        return None
    question = rng.choice([
        "Solve the system of inequalities {a} and {b}.", "Find all {v} that satisfy both {a} and {b}.",
        "Solve {a} and {b}.", "Solve the compound inequality {a} and {b}.",
    ]).format(a=t1, b=t2, v=v)
    latex = question.replace(t1, f"${t1}$").replace(t2, f"${t2}$")
    key = ("ineq_system", t1, t2)

    def build(err: str | None) -> Solution | None:
        rays = [r1, r2]
        steps = [*s1, *s2]
        if err == "sign_not_reversed":
            if p1[0] > 0:
                return None
            wrong = Ray(FLIP[r1.op], r1.c)
            steps = [*s1[:-1], wrong.text(v), *s2]
            rays = [wrong, r2]
        if err == "invalid_step_correct_final":
            bad = Ray(r1.op, r1.c + rng.choice([1, 2, -1, -2]))
            steps = [*s1[:-1], bad.text(v), *s2]
        iv = interval_of(rays)
        if err == "one_inequality":
            iv = interval_of([r2])
        elif err == "union_instead":
            if truth is None:
                return None
            final = f"{r1.text(v)} or {r2.text(v)}"
            if rays[0].op[0] != rays[1].op[0]:
                final = "all real numbers"
            return _sol(steps, final)
        elif err == "endpoint_swap":
            if iv is None:
                return None
            lo, lo_c, hi, hi_c = iv
            iv = (lo, not lo_c, hi, hi_c) if lo is not None else (lo, lo_c, hi, not hi_c)
        elif err == "final_transcription":
            if iv is None:
                return None
            lo, lo_c, hi, hi_c = iv
            iv = (lo + 1, lo_c, hi, hi_c) if lo is not None and (hi is None or lo + 1 < hi) else (lo, lo_c, hi + 1, hi_c) if hi is not None else None
            if iv is None:
                return None
        elif err not in (None, "sign_not_reversed", "invalid_step_correct_final"):
            return None
        final = interval_text(iv, v, rng)
        if err and err != "invalid_step_correct_final" and final == interval_text(truth, v, random.Random(0)):
            return None
        return _sol([*steps, final] if iv is not None else steps, final)

    names = [("one_inequality", 3), ("union_instead", 3), ("sign_not_reversed", 3), ("endpoint_swap", 3),
             ("final_transcription", 2), ("invalid_step_correct_final", 1)]
    return Instance("ineq_system", key, question, latex, "Algebra I", build(None),
                    {n: (lambda n=n: build(n)) for n, _ in names}, dict(names))


_SIGN_CAP = {"positive": (1, None), "negative": (None, -1), "": (None, None)}


def _condition(rng: random.Random, v: str, bounded: bool):
    """One inequality for an integer question: (text, steps, interval, kind)."""
    kind = rng.choice(["compound", "absolute", "quadratic"] if bounded else ["linear", "linear", "absolute"])
    if kind == "linear":
        t, s, ray, _ = linear_inequality(rng, v)
        return t, s, interval_of([ray]), kind
    if kind == "absolute":
        t, s, iv, _ = absolute_inequality(rng, v)
        return t, s, iv, kind
    if kind == "compound":
        t, s, iv, _ = compound_inequality(rng, v)
        return t, s, iv, kind
    t, s, iv, _ = quadratic_inequality(rng, v)
    return t, s, iv, kind


def int_extreme(rng: random.Random) -> Instance | None:
    v = rng.choice(VARS)
    text, steps, iv, kind = _condition(rng, v, bounded=False)
    want = rng.choice(["smallest", "largest"])
    lo, _lo_c, hi, _hi_c = iv
    if (want == "smallest" and lo is None) or (want == "largest" and hi is None):
        want = "largest" if want == "smallest" else "smallest"
    sign = rng.choice(["", "", "positive", "negative"])
    cap = _SIGN_CAP[sign]
    truth = extreme_int(iv, cap, want)
    if truth is None:
        return None
    noun = rng.choice(["integer", "integer"]) if not sign else f"{sign} integer"
    word = {"smallest": rng.choice(["smallest", "least"]), "largest": rng.choice(["largest", "greatest"])}[want]
    question = rng.choice([
        "What is the {w} {n} {v} such that {t}?", "Find the {w} {n} {v} for which {t}.", "What is the {w} {n} value of {v} such that {t}?",
        "Find the {w} {n} {v} satisfying {t}.",
    ]).format(w=word, n=noun, v=v, t=text)
    latex = question.replace(text, f"${text}$")
    key = ("int_extreme", text, want, sign)
    boundary = (lo if want == "smallest" else hi)
    strict_int_boundary = boundary is not None and boundary.denominator == 1 and not (iv[1] if want == "smallest" else iv[3])

    def build(err: str | None) -> Solution | None:
        st = list(steps)
        value = truth
        if err == "boundary_included":
            if not strict_int_boundary:
                return None
            value = int(boundary)
            if value == truth:
                return None
        elif err == "rounded_wrong_way":
            if boundary is None or boundary.denominator == 1:
                return None
            value = math.floor(boundary) if want == "smallest" else math.ceil(boundary)
            if value == truth:
                return None
        elif err == "invalid_step_correct_final":
            if kind != "linear":
                return None
            st[-1] = st[-1].rsplit(" ", 1)[0] + " " + num(boundary + rng.choice([2, -2, 3]))
        elif err == "final_transcription":
            value = truth + rng.choice([-2, -1, 1, 2])
        elif err is not None:
            return None
        final = rng.choice([f"{value}", f"{v} = {value}", f"the {word} {noun} is {value}"])
        return _sol([*st, f"{v} = {value}"], final)

    names = [("boundary_included", 3), ("rounded_wrong_way", 3), ("final_transcription", 2), ("invalid_step_correct_final", 1)]
    return Instance("int_extreme", key, question, latex, "Algebra I", build(None), {n: (lambda n=n: build(n)) for n, _ in names}, dict(names))


def _int_aggregate(rng: random.Random, family: str) -> Instance | None:
    v = rng.choice(VARS)
    text, steps, iv, _ = _condition(rng, v, bounded=True)
    sign = rng.choice(["", "", "positive"]) if family == "int_count" else ""
    cap = _SIGN_CAP[sign]
    ints = integers_in(iv, *cap)
    if not ints or len(ints) > 40:
        return None
    noun = f"{sign} integers" if sign else "integers"
    if family == "int_count":
        question = rng.choice([
            "How many {n} {v} satisfy {t}?", "How many {n} are in the solution set of {t}?", "Find the number of {n} {v} such that {t}.",
            "How many {n} satisfy {t}?",
        ]).format(n=noun, v=v, t=text)
        goal = "number"
    else:
        question = rng.choice(["What is the sum of all integers {v} such that {t}?", "Find the sum of all integers {v} satisfying {t}.",
                               "Find the sum of the integer solutions of {t}."]).format(v=v, t=text)
        goal = "sum"
    latex = question.replace(text, f"${text}$")
    key = (family, text, sign)
    lo, lo_c, hi, hi_c = iv
    strict_ends = [e for e, closed in ((lo, lo_c), (hi, hi_c)) if e is not None and e.denominator == 1 and not closed]

    def build(err: str | None) -> Solution | None:
        st = list(steps)
        listed = list(ints)
        if err == "endpoints_counted":
            extra = [int(e) for e in strict_ends if (cap[0] is None or e >= cap[0])]
            if not extra:
                return None
            listed = sorted({*listed, *extra})
        elif err == "off_by_one":
            if family != "int_count" or len(listed) < 2:
                return None
            value = listed[-1] - listed[0]
            return _sol([*st, f"{listed[-1]} - {listed[0]} = {value}"], _final(value))
        elif err == "positives_only":
            if family != "int_sum" or listed[0] >= 0:
                return None
            listed = [k for k in listed if k > 0]
        elif err == "invalid_step_correct_final":
            st = [*st[:-1], st[-1].replace(num(hi), num(hi + 2), 1) if hi is not None else st[-1]]
            if st == steps:
                return None
        elif err not in (None, "final_transcription"):
            return None
        value = len(listed) if family == "int_count" else sum(listed)
        if err == "final_transcription":
            value += rng.choice([-2, -1, 1, 2])
        shown = ", ".join(str(k) for k in listed)
        work = f"The integers are {shown}" if family == "int_count" else " + ".join(f"({k})" if k < 0 else str(k) for k in listed) + f" = {sum(listed)}"
        return Solution([*(Step("Solve", s) for s in st), Step("List the integers" if family == "int_count" else "Add them", work)],
                        _final(value), str(value))

    def _final(value: int) -> str:
        return rng.choice([str(value), f"the {goal} is {value}", f"there are {value}" if family == "int_count" else f"the sum is {value}"])

    names = [("endpoints_counted", 3), ("off_by_one", 3), ("positives_only", 3), ("final_transcription", 2), ("invalid_step_correct_final", 1)]
    return Instance(family, key, question, latex, "Algebra I", build(None), {n: (lambda n=n: build(n)) for n, _ in names}, dict(names))


def int_count(rng: random.Random) -> Instance | None:
    return _int_aggregate(rng, "int_count")


def int_sum(rng: random.Random) -> Instance | None:
    return _int_aggregate(rng, "int_sum")


FAMILIES = {"ineq_system": ineq_system, "int_extreme": int_extreme, "int_count": int_count, "int_sum": int_sum}


def generate(seed: int = 2030, n_dev: int = 40, n_test: int = 60) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    seen: set = set()
    splits: dict[str, list[dict]] = {"cond_dev": [], "cond_test": []}
    for family, make in FAMILIES.items():
        made, attempts = 0, 0
        while made < n_dev + n_test and attempts < 80 * (n_dev + n_test):
            attempts += 1
            inst = make(rng)
            if inst is None or inst.key in seen or inst.correct is None:
                continue
            seen.add(inst.key)
            split = "cond_dev" if made < n_dev else "cond_test"
            splits[split].extend(trig_examples(inst, rng, f"{family}-{made:04d}"))
            made += 1
    for split, rows in splits.items():
        for i, row in enumerate(rows):
            row["id"] = f"{split}-{i:05d}"
            row["split"] = split
    return splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=2030)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    write(generate(args.seed), args.out, args.seed)


if __name__ == "__main__":
    main()
