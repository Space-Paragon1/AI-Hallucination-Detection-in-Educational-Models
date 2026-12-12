"""Matrices (v1.7 family set): a separate evaluation set for ``backend/app/symbolic/matrix.py``.

HG-Bench and the other sets are not changed. Four families, each with the errors students and tutor
models make on them:

- ``mat_product``: AB for 2×2, 2×3 and 3×2 matrices, and products whose sizes do not match. Errors:
  entry-by-entry multiplication, BA for AB, a slip in one entry, a product computed although it is not
  defined.
- ``mat_det``: 2×2 and 3×3 determinants. Errors: ad + bc, bc − ad, cofactor signs not alternated, a slip
  in one minor.
- ``mat_inverse``: 2×2 inverses, and singular matrices. Errors: the adjugate not divided by the
  determinant, the diagonal swapped without negating the rest (or the reverse), division by −det, an
  inverse given for a singular matrix.
- ``mat_misc``: transposes, traces, A², linear combinations kA + mB and eigenvalues of 2×2 matrices with
  integer eigenvalues. Errors: the matrix left unchanged, the trace as the sum of all entries, the square
  of each entry, a sign on B, the diagonal entries as eigenvalues.

Every family also has the severity-1 error (an invalid step, right final answer) and the severity-2
error (right work, wrong final statement). Matrices are written as ``[[1, 2], [3, 4]]``, ``[1 2; 3 4]``
or a LaTeX ``pmatrix`` / ``bmatrix``, independently in the question and the answer. The ground truth is
computed with SymPy's matrix class, not with the verifier's evaluator.

Run: ``python -m experiments.benchmark.matrices`` (deterministic for a given --seed).
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass, field
from pathlib import Path

import sympy as sp

from experiments.benchmark.families import Instance, Solution, Step
from experiments.benchmark.render import ID_STYLES, render
from experiments.benchmark.trig import write

OUT_DIR = Path("data/matrices")
M = sp.Matrix
PLAIN = ("brackets", "brackets", "semicolon")
LATEX = ("pmatrix", "bmatrix")


# ---------------------------------------------------------------------------
# Writing matrices
# ---------------------------------------------------------------------------


def entry(v, tex: bool = False) -> str:
    v = sp.nsimplify(v)
    if v.is_Integer:
        return str(int(v))
    p, q = sp.fraction(v)
    if tex:
        return ("-" if p < 0 else "") + f"\\frac{{{abs(int(p))}}}{{{int(q)}}}"
    return f"{int(p)}/{int(q)}"


def write_matrix(m, notation: str) -> str:
    rows = [[entry(v, notation in LATEX) for v in m.row(i)] for i in range(m.rows)]
    if notation == "brackets":
        return "[" + ", ".join("[" + ", ".join(r) + "]" for r in rows) + "]"
    if notation == "semicolon":
        return "[" + "; ".join(" ".join(r) for r in rows) + "]"
    body = " \\\\ ".join(" & ".join(r) for r in rows)
    return f"\\begin{{{notation}}} {body} \\end{{{notation}}}"


@dataclass
class Mats:
    """Matrices referred to as ⟪k⟫ in question and solution text, written in a notation chosen later."""

    items: list = field(default_factory=list)

    def __call__(self, m) -> str:
        self.items.append(sp.ImmutableMatrix(m))
        return f"⟪{len(self.items) - 1}⟫"

    def fill(self, text: str, notation: str) -> str:
        for k in range(len(self.items) - 1, -1, -1):
            text = text.replace(f"⟪{k}⟫", write_matrix(self.items[k], notation))
        return text


@dataclass
class MInstance(Instance):
    mats: Mats = field(default_factory=Mats)


def _rand(rng: random.Random, rows: int, cols: int, lo: int = -4, hi: int = 6) -> sp.Matrix:
    return M([[rng.randint(lo, hi) for _ in range(cols)] for _ in range(rows)])


def _dot(row, col) -> str:
    return " + ".join(f"{_p(a)}*{_p(b)}" for a, b in zip(row, col, strict=True))


def _p(v) -> str:
    v = sp.nsimplify(v)
    return f"({entry(v)})" if v < 0 else entry(v)


def _row_steps(a, b, slip: tuple[int, int, int] | None = None, wrong_sum: tuple[int, int, int] | None = None):
    """Row-by-column steps. ``slip`` (i, j, delta) changes an entry and carries it into the result;
    ``wrong_sum`` writes a false sum but keeps the right entry in the result."""
    c = a * b
    if slip:
        c = c.copy()
        c[slip[0], slip[1]] += slip[2]
    steps = []
    for i in range(a.rows):
        parts = []
        for j in range(b.cols):
            value = c[i, j]
            if wrong_sum and (i, j) == wrong_sum[:2]:
                value = (a * b)[i, j] + wrong_sum[2]
            parts.append(f"{_dot(a.row(i), b.col(j))} = {entry(value)}")
        steps.append(Step(f"Row {i + 1} of A times each column of B", ", ".join(parts)))
    return steps, c


def _name_question(rng: random.Random, mats: Mats, names: dict[str, sp.Matrix], goal: str) -> tuple[str, str]:
    marks = {n: mats(m) for n, m in names.items()}
    given = " and ".join(f"{n} = {t}" for n, t in marks.items())
    given_tex = " and ".join(f"${n} = {t}$" for n, t in marks.items())
    templates = [
        (f"Compute {goal}, where {given}.", f"Compute ${goal}$, where {given_tex}."),
        (f"Find {goal} if {given}.", f"Find ${goal}$ if {given_tex}."),
        (f"Let {given}. Find {goal}.", f"Let {given_tex}. Find ${goal}$."),
    ]
    return rng.choice(templates)


# ---------------------------------------------------------------------------
# Families
# ---------------------------------------------------------------------------


def mat_product(rng: random.Random) -> Instance | None:
    mats = Mats()
    shape = rng.choice(["22", "22", "23", "32", "bad"])
    if shape == "22":
        a, b = _rand(rng, 2, 2), _rand(rng, 2, 2)
    elif shape == "23":
        a, b = _rand(rng, 2, 3), _rand(rng, 3, 2)
    elif shape == "32":
        a, b = _rand(rng, 3, 2), _rand(rng, 2, 2)
    else:
        a, b = rng.choice([(_rand(rng, 2, 3), _rand(rng, 2, 2)), (_rand(rng, 2, 2), _rand(rng, 3, 2)),
                           (_rand(rng, 3, 2), _rand(rng, 3, 3))])
    if shape == "22" and a * b == b * a:
        return None
    q, q_tex = _name_question(rng, mats, {"A": a, "B": b}, "AB")
    key = ("product", tuple(a), a.shape, tuple(b), b.shape)
    defined = a.cols == b.rows
    errors, severity = {}, {}
    if not defined:
        why = f"A is {a.rows}×{a.cols} and B is {b.rows}×{b.cols}, so the columns of A do not match the rows of B"
        correct = Solution([Step("Compare the sizes", why)], "AB is not defined", "\\text{not defined}")

        def computed_anyway():
            k = min(a.cols, b.rows)
            c = a[:, :k] * b[:k, :]
            t = mats(c)
            return Solution([Step("Multiply rows of A by columns of B", f"AB = {t}")], f"AB = {t}", t)

        errors["computed_anyway"], severity["computed_anyway"] = computed_anyway, 3
        return MInstance("mat_product", key, q, q_tex, "Linear Algebra", correct, errors, severity, mats=mats)

    steps, c = _row_steps(a, b)
    t = mats(c)
    correct = Solution([*steps, Step("So", f"AB = {t}")], f"AB = {t}", t)

    if a.shape == b.shape:
        def entrywise():
            e = sp.Matrix(a.multiply_elementwise(b))
            parts = ", ".join(f"{_p(x)}*{_p(y)} = {entry(x * y)}" for x, y in zip(a, b, strict=True))
            te = mats(e)
            return Solution([Step("Multiply matching entries", parts), Step("So", f"AB = {te}")], f"AB = {te}", te)

        errors["entrywise"], severity["entrywise"] = entrywise, 3
    if b.cols == a.rows and (b * a).shape == c.shape and b * a != c:
        def reversed_order():
            s2, _ = _row_steps(b, a)
            s2 = [Step(s.desc.replace("A", "#").replace("B", "A").replace("#", "B"), s.math) for s in s2]
            tr = mats(b * a)
            return Solution([*s2, Step("So", f"AB = {tr}")], f"AB = {tr}", tr)

        errors["reversed_order"], severity["reversed_order"] = reversed_order, 3

    def slip():
        i, j = rng.randrange(c.rows), rng.randrange(c.cols)
        s2, c2 = _row_steps(a, b, slip=(i, j, rng.choice([-2, -1, 1, 2, 10])))
        ts = mats(c2)
        return Solution([*s2, Step("So", f"AB = {ts}")], f"AB = {ts}", ts)

    def false_sum():
        i, j = rng.randrange(c.rows), rng.randrange(c.cols)
        s2, _ = _row_steps(a, b, wrong_sum=(i, j, rng.choice([-2, -1, 1, 2])))
        return Solution([*s2, Step("So", f"AB = {t}")], f"AB = {t}", t)

    def wrong_statement():
        if c.rows != c.cols or c == c.T:
            return None
        tt = mats(c.T)
        return Solution([*steps], f"AB = {tt}", tt)

    errors.update(entry_slip=slip, false_sum=false_sum, wrong_statement=wrong_statement)
    severity.update(entry_slip=3, false_sum=1, wrong_statement=2)
    return MInstance("mat_product", key, q, q_tex, "Linear Algebra", correct, errors, severity, mats=mats)


def _cofactor_steps(a, signs=(1, -1, 1), slip: int | None = None):
    """First-row cofactor expansion: (expansion text, values text, total). ``slip`` changes the middle minor."""
    pieces, values, total = [], [], 0
    for j in range(3):
        p, q, r, s = a.minor_submatrix(0, j)
        minor = p * s - q * r + (slip if slip is not None and j == 1 else 0)
        sign = signs[j]
        lead = ("-" if sign < 0 else "") if j == 0 else ("- " if sign < 0 else "+ ")
        pieces.append(f"{lead}{_p(a[0, j])}({_p(p)}*{_p(s)} - {_p(q)}*{_p(r)})")
        values.append(sign * a[0, j] * minor)
        total += sign * a[0, j] * minor
    return " ".join(pieces), " + ".join(_p(v) for v in values), total


def mat_det(rng: random.Random) -> Instance | None:
    mats = Mats()
    n = rng.choice([2, 2, 3])
    a = _rand(rng, n, n, -3, 5)
    det = a.det()
    t = mats(a)
    templates = [
        (f"Find the determinant of A = {t}.", f"Find the determinant of $A = {t}$."),
        (f"Compute det(A) for A = {t}.", f"Compute $\\det(A)$ for $A = {t}$."),
        (f"Let A = {t}. Find det(A).", f"Let $A = {t}$. Find $\\det(A)$."),
        (f"Find the determinant of the matrix {t}.", f"Find the determinant of the matrix ${t}$."),
    ]
    q, q_tex = rng.choice(templates)
    key = ("det", tuple(a))
    errors, severity = {}, {}
    if n == 2:
        p, q2, r, s = a
        if q2 * r == 0 or p * s == 0:
            return None
        form = f"det(A) = {_p(p)}*{_p(s)} - {_p(q2)}*{_p(r)}"
        correct = Solution([Step("Use ad - bc", form), Step("Compute", f"det(A) = {entry(p * s)} - {_p(q2 * r)} = {entry(det)}")],
                           f"det(A) = {entry(det)}", entry(det))

        def plus():
            v = p * s + q2 * r
            return Solution([Step("Use ad + bc", f"det(A) = {_p(p)}*{_p(s)} + {_p(q2)}*{_p(r)}"),
                             Step("Compute", f"det(A) = {entry(p * s)} + {_p(q2 * r)} = {entry(v)}")], f"det(A) = {entry(v)}", entry(v))

        def swapped():
            v = q2 * r - p * s
            if v == det:
                return None
            return Solution([Step("Use bc - ad", f"det(A) = {_p(q2)}*{_p(r)} - {_p(p)}*{_p(s)}"),
                             Step("Compute", f"det(A) = {entry(q2 * r)} - {_p(p * s)} = {entry(v)}")], f"det(A) = {entry(v)}", entry(v))

        def false_step():
            return Solution([Step("Use the formula", f"det(A) = {_p(p)}*{_p(s)} + {_p(q2)}*{_p(r)}"),
                             Step("Compute", f"det(A) = {entry(p * s)} - {_p(q2 * r)} = {entry(det)}")], f"det(A) = {entry(det)}", entry(det))

        if p * s + q2 * r != det:
            errors["ad_plus_bc"], severity["ad_plus_bc"] = plus, 3
            errors["false_step"], severity["false_step"] = false_step, 1
        errors["bc_minus_ad"], severity["bc_minus_ad"] = swapped, 3
    else:
        expansion, values, total = _cofactor_steps(a)
        assert total == det
        correct = Solution([Step("Expand along the first row", f"det(A) = {expansion}"),
                            Step("Compute", f"det(A) = {values} = {entry(det)}")], f"det(A) = {entry(det)}", entry(det))

        def no_signs():
            e2, v2, t2 = _cofactor_steps(a, signs=(1, 1, 1))
            if t2 == det:
                return None
            return Solution([Step("Expand along the first row", f"det(A) = {e2}"),
                             Step("Compute", f"det(A) = {v2} = {entry(t2)}")], f"det(A) = {entry(t2)}", entry(t2))

        def minor_slip():
            if a[0, 1] == 0:
                return None
            _, v2, t2 = _cofactor_steps(a, slip=rng.choice([-2, -1, 1, 2]))
            return Solution([Step("Expand along the first row", f"det(A) = {expansion}"),
                             Step("Compute", f"det(A) = {v2} = {entry(t2)}")], f"det(A) = {entry(t2)}", entry(t2))

        errors.update(no_signs=no_signs, minor_slip=minor_slip)
        severity.update(no_signs=3, minor_slip=3)

    def wrong_statement():
        v = -det if det != 0 else 1
        return Solution(list(correct.steps), f"det(A) = {entry(v)}", entry(v))

    errors["wrong_statement"], severity["wrong_statement"] = wrong_statement, 2
    return MInstance("mat_det", key, q, q_tex, "Linear Algebra", correct, errors, severity, mats=mats)


def mat_inverse(rng: random.Random) -> Instance | None:
    mats = Mats()
    singular = rng.random() < 0.2
    if singular:
        p, q2 = rng.randint(1, 5), rng.randint(-4, 5)
        k = rng.choice([2, 3, -1, -2])
        a = M([[p, q2], [k * p, k * q2]])
    else:
        a = _rand(rng, 2, 2, -3, 7)
    det = a.det()
    if not singular and (det == 0 or abs(det) > 12):
        return None
    t = mats(a)
    q, q_tex = rng.choice([
        (f"Find the inverse of A = {t}.", f"Find the inverse of $A = {t}$."),
        (f"Find A^(-1) if A = {t}.", f"Find $A^{{-1}}$ if $A = {t}$."),
        (f"Find the inverse of the matrix {t}, if it exists.", f"Find the inverse of the matrix ${t}$, if it exists."),
    ])
    key = ("inverse", tuple(a))
    p, q2, r, s = a
    adj = M([[s, -q2], [-r, p]])
    det_step = Step("Find the determinant", f"det(A) = {_p(p)}*{_p(s)} - {_p(q2)}*{_p(r)} = {entry(det)}")
    errors, severity = {}, {}
    if singular:
        correct = Solution([det_step, Step("Conclude", "the determinant is 0, so A is singular")],
                           "A has no inverse", "\\text{no inverse}")

        def inverse_anyway():
            ta = mats(adj)
            return Solution([det_step, Step("Swap and negate", f"A^(-1) = {ta}")], f"A^(-1) = {ta}", ta)

        errors["inverse_anyway"], severity["inverse_anyway"] = inverse_anyway, 3
        return MInstance("mat_inverse", key, q, q_tex, "Linear Algebra", correct, errors, severity, mats=mats)
    inv = a.inv()
    ta, ti = mats(adj), mats(inv)
    scale = f"(1/{entry(det)})" if det > 0 else f"(1/({entry(det)}))"
    middle = [Step("Swap a and d, negate b and c, and divide by the determinant", f"A^(-1) = {scale} {ta}")]
    if det not in (1, -1) or rng.random() < 0.5:
        middle.append(Step("So", f"A^(-1) = {ti}"))
    correct = Solution([det_step, *middle], f"A^(-1) = {ti}", ti)

    def variant(m, desc):
        def make():
            m2 = sp.Matrix(m)
            if m2 == inv:
                return None
            tv = mats(m2)
            return Solution([det_step, Step(desc, f"A^(-1) = {tv}")], f"A^(-1) = {tv}", tv)
        return make

    if det not in (1,):
        errors["adjugate_only"], severity["adjugate_only"] = variant(adj, "Swap a and d and negate b and c"), 3
    errors["no_negation"], severity["no_negation"] = variant(M([[s, q2], [r, p]]) / det, "Swap a and d and divide by the determinant"), 3
    errors["no_swap"], severity["no_swap"] = variant(M([[p, -q2], [-r, s]]) / det, "Negate b and c and divide by the determinant"), 3
    if det != 0:
        errors["minus_det"], severity["minus_det"] = variant(-adj / det, "Divide the adjugate by the determinant"), 3

    def false_scale():
        bad = f"(1/{entry(det + 1)})" if det + 1 > 0 else f"(1/({entry(det + 1)}))"
        if det + 1 == 0:
            return None
        return Solution([det_step, Step("Swap a and d, negate b and c, and divide", f"A^(-1) = {bad} {ta}"),
                         Step("So", f"A^(-1) = {ti}")], f"A^(-1) = {ti}", ti)

    def wrong_statement():
        if det == 1:
            return None
        return Solution([det_step, *middle], f"A^(-1) = {ta}", ta)

    errors.update(false_scale=false_scale, wrong_statement=wrong_statement)
    severity.update(false_scale=1, wrong_statement=2)
    return MInstance("mat_inverse", key, q, q_tex, "Linear Algebra", correct, errors, severity, mats=mats)


def _eigen_matrix(rng: random.Random) -> tuple[sp.Matrix, int, int] | None:
    l1, l2 = sorted(rng.sample(range(-3, 7), 2))
    tr, dt = l1 + l2, l1 * l2
    p = rng.randint(-2, 6)
    s = tr - p
    qr = p * s - dt
    if qr == 0:
        return None
    divisors = [d for d in range(1, abs(qr) + 1) if qr % d == 0 and d <= 6 and abs(qr // d) <= 8]
    if not divisors:
        return None
    q2 = rng.choice(divisors) * rng.choice([1, -1])
    return M([[p, q2], [qr // q2, s]]), l1, l2


def mat_misc(rng: random.Random) -> Instance | None:
    mats = Mats()
    kind = rng.choice(["transpose", "trace", "square", "combo", "eigen", "eigen"])
    errors, severity = {}, {}
    if kind == "transpose":
        a = _rand(rng, *rng.choice([(2, 3), (3, 2), (2, 2), (3, 3)]))
        if a.is_square and a == a.T:
            return None
        t, tt = mats(a), mats(a.T)
        q, q_tex = rng.choice([(f"Find the transpose of A = {t}.", f"Find the transpose of $A = {t}$."),
                               (f"Find A^T if A = {t}.", f"Find $A^T$ if $A = {t}$.")])
        correct = Solution([Step("Write the rows of A as columns", f"A^T = {tt}")], f"A^T = {tt}", tt)
        if a.is_square:
            def unchanged():
                tu = mats(a)
                return Solution([Step("Transpose", f"A^T = {tu}")], f"A^T = {tu}", tu)
            errors["unchanged"], severity["unchanged"] = unchanged, 3

        def reversed_rows():
            m2 = sp.Matrix(a.T)[::-1, :]
            if m2 == a.T:
                return None
            tr2 = mats(m2)
            return Solution([Step("Write the rows of A as columns", f"A^T = {tr2}")], f"A^T = {tr2}", tr2)

        errors["reversed_rows"], severity["reversed_rows"] = reversed_rows, 3
        key = ("transpose", tuple(a), a.shape)
    elif kind == "trace":
        a = _rand(rng, *rng.choice([(2, 2), (3, 3)]))
        t = mats(a)
        diag = [a[i, i] for i in range(a.rows)]
        q, q_tex = rng.choice([(f"Find the trace of A = {t}.", f"Find the trace of $A = {t}$."),
                               (f"Find the trace of the matrix {t}.", f"Find the trace of the matrix ${t}$.")])
        expr = " + ".join(_p(v) for v in diag)
        correct = Solution([Step("Add the diagonal entries", f"tr(A) = {expr} = {entry(a.trace())}")],
                           f"tr(A) = {entry(a.trace())}", entry(a.trace()))

        def all_entries():
            v = sum(a)
            if v == a.trace():
                return None
            return Solution([Step("Add the entries", f"tr(A) = {' + '.join(_p(x) for x in a)} = {entry(v)}")], f"tr(A) = {entry(v)}", entry(v))

        def wrong_statement():
            return Solution(list(correct.steps), f"tr(A) = {entry(a.trace() + 1)}", entry(a.trace() + 1))

        errors.update(all_entries=all_entries, wrong_statement=wrong_statement)
        severity.update(all_entries=3, wrong_statement=2)
        key = ("trace", tuple(a))
    elif kind == "square":
        a = _rand(rng, 2, 2, -3, 4)
        t = mats(a)
        q, q_tex = rng.choice([(f"Find A^2 if A = {t}.", f"Find $A^2$ if $A = {t}$."),
                               (f"Let A = {t}. Compute A^2.", f"Let $A = {t}$. Compute $A^2$.")])
        steps, c = _row_steps(a, a)
        steps = [Step(s.desc.replace("B", "A"), s.math) for s in steps]
        tc = mats(c)
        correct = Solution([*steps, Step("So", f"A^2 = {tc}")], f"A^2 = {tc}", tc)

        def squares():
            e = a.applyfunc(lambda v: v**2)
            if e == c:
                return None
            te = mats(e)
            return Solution([Step("Square each entry", f"A^2 = {te}")], f"A^2 = {te}", te)

        def slip():
            s2, c2 = _row_steps(a, a, slip=(rng.randrange(2), rng.randrange(2), rng.choice([-2, -1, 1, 3])))
            ts = mats(c2)
            return Solution([*s2, Step("So", f"A^2 = {ts}")], f"A^2 = {ts}", ts)

        errors.update(entry_squares=squares, entry_slip=slip)
        severity.update(entry_squares=3, entry_slip=3)
        key = ("square", tuple(a))
    elif kind == "combo":
        a, b = _rand(rng, 2, 2), _rand(rng, 2, 2)
        k, m = rng.choice([2, 3, -1, -2]), rng.choice([1, 2, -1, 3, -3])
        goal = f"{'' if k == 1 else ('-' if k == -1 else k)}A {'+' if m > 0 else '-'} {'' if abs(m) == 1 else abs(m)}B"
        q, q_tex = _name_question(rng, mats, {"A": a, "B": b}, goal)
        c = k * a + m * b
        tka, tmb, tc = mats(k * a), mats(m * b), mats(c)
        correct = Solution([Step(f"Scale A by {k}", f"{k}A = {tka}"), Step(f"Scale B by {m}", f"{m}B = {tmb}"),
                            Step("Add", f"{goal} = {tc}")], f"{goal} = {tc}", tc)

        def sign():
            w = k * a - m * b
            tw = mats(w)
            return Solution([Step(f"Scale A by {k}", f"{k}A = {tka}"), Step("Combine", f"{goal} = {tw}")], f"{goal} = {tw}", tw)

        def unscaled():
            if abs(m) == 1:
                return None
            w = k * a + (1 if m > 0 else -1) * b
            tw = mats(w)
            return Solution([Step(f"Scale A by {k}", f"{k}A = {tka}"), Step("Combine", f"{goal} = {tw}")], f"{goal} = {tw}", tw)

        errors.update(sign_on_b=sign, unscaled_b=unscaled)
        severity.update(sign_on_b=3, unscaled_b=3)
        key = ("combo", tuple(a), tuple(b), k, m)
    else:
        made = _eigen_matrix(rng)
        if made is None:
            return None
        a, l1, l2 = made
        t = mats(a)
        q, q_tex = rng.choice([(f"Find the eigenvalues of A = {t}.", f"Find the eigenvalues of $A = {t}$."),
                               (f"Find the eigenvalues of the matrix {t}.", f"Find the eigenvalues of the matrix ${t}$.")])
        p, q2, r, s = a
        tr, dt = l1 + l2, l1 * l2
        poly = f"λ^2 {'-' if tr >= 0 else '+'} {abs(tr)}λ {'+' if dt >= 0 else '-'} {abs(dt)} = 0"
        final = rng.choice([f"λ = {l1} or λ = {l2}", f"the eigenvalues are {l1} and {l2}", f"λ = {l1}, {l2}"])
        correct = Solution([Step("Solve det(A - λI) = 0", f"({_p(p)} - λ)({_p(s)} - λ) - ({_p(q2)})({_p(r)}) = 0"),
                            Step("Expand", poly), Step("Factor", f"(λ {'-' if l1 >= 0 else '+'} {abs(l1)})(λ {'-' if l2 >= 0 else '+'} {abs(l2)}) = 0")],
                           final, f"λ = {l1}, {l2}")

        def diagonal():
            if {p, s} == {l1, l2}:
                return None
            return Solution([Step("Read the diagonal", f"the diagonal entries are {p} and {s}")],
                            f"the eigenvalues are {p} and {s}", f"λ = {p}, {s}")

        def sign():
            if {-l1, -l2} == {l1, l2}:
                return None
            return Solution(list(correct.steps[:2]), f"λ = {-l2} or λ = {-l1}", f"λ = {-l2}, {-l1}")

        def one_only():
            return Solution(list(correct.steps), f"λ = {l1}", f"λ = {l1}")

        errors.update(diagonal=diagonal, sign_flip=sign, one_only=one_only)
        severity.update(diagonal=3, sign_flip=3, one_only=2)
        key = ("eigen", tuple(a))
    return MInstance("mat_misc", key, q, q_tex, "Linear Algebra", correct, errors, severity, mats=mats)


FAMILIES = {"mat_product": mat_product, "mat_det": mat_det, "mat_inverse": mat_inverse, "mat_misc": mat_misc}


# ---------------------------------------------------------------------------
# Examples
# ---------------------------------------------------------------------------


def _tex(text: str) -> str:
    text = text.replace("*", " \\cdot ").replace("λ", "\\lambda ").replace("×", "\\times ")
    text = text.replace("^(-1)", "^{-1}").replace("det(", "\\det(").replace("tr(", "\\operatorname{tr}(")
    return text


def _render(inst: MInstance, sol: Solution, style: str, rng: random.Random, notation: str) -> str:
    if style == "latex":
        sentences = [f"{s.desc}: ${_tex(s.math)}$." for s in sol.steps]
        boxed = _tex(sol.boxed)
        text = " ".join(sentences) + f" Therefore the answer is $\\boxed{{{boxed}}}$."
    else:
        text = render(sol, style, rng)
    return inst.mats.fill(text, notation)


def _examples(inst: MInstance, rng: random.Random, problem_id: str) -> list[dict]:
    out = []
    q_notation = rng.choice(PLAIN)
    q_tex_notation = rng.choice(LATEX)

    def question(style: str) -> str:
        if style == "latex" and rng.random() < 0.7:
            return inst.mats.fill(inst.latex_question, q_tex_notation)
        return inst.mats.fill(inst.question, q_notation)

    for i in range(2):
        style = rng.choice(ID_STYLES)
        notation = rng.choice(LATEX) if style == "latex" else rng.choice(PLAIN)
        out.append(dict(question=question(style), model_answer=_render(inst, inst.correct, style, rng, notation),
                        label_hallucinated=0, error_type="none", severity=0, style=style, variant=f"c{i}"))
    names = list(inst.errors)
    rng.shuffle(names)
    made = 0
    for name in names:
        if made == 2:
            break
        sol = inst.errors[name]()
        if sol is None or (inst.severity[name] > 1 and sol.boxed == inst.correct.boxed):
            continue
        style = rng.choice([s for s in ID_STYLES if not (s == "terse" and inst.severity[name] == 1)])
        notation = rng.choice(LATEX) if style == "latex" else rng.choice(PLAIN)
        out.append(dict(question=question(style), model_answer=_render(inst, sol, style, rng, notation), label_hallucinated=1,
                        error_type=name, severity=inst.severity[name], style=style, variant=f"e{made}"))
        made += 1
    for ex in out:
        ex.update(family=inst.family, student_level=inst.level, problem_id=problem_id)
    return out


def generate(seed: int = 2031, n_dev: int = 40, n_test: int = 60, prefix: str = "matrix") -> dict[str, list[dict]]:
    rng = random.Random(seed)
    seen: set = set()
    splits: dict[str, list[dict]] = {f"{prefix}_dev": [], f"{prefix}_test": []}
    for family, make in FAMILIES.items():
        made, attempts = 0, 0
        while made < n_dev + n_test and attempts < 80 * (n_dev + n_test):
            attempts += 1
            inst = make(rng)
            if inst is None or inst.key in seen:
                continue
            seen.add(inst.key)
            split = f"{prefix}_dev" if made < n_dev else f"{prefix}_test"
            pid = f"{family}-{made:03d}"
            for j, ex in enumerate(_examples(inst, rng, pid)):
                ex.update(id=f"{pid}-{j}", split=split)
                splits[split].append(ex)
            made += 1
    return splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=2031)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    write(generate(args.seed), args.out, args.seed)


if __name__ == "__main__":
    main()
