"""Problem families with ground-truth solutions and realistic, propagating errors.

Each family returns an ``Instance``: a question, a correct step-by-step ``Solution`` and a set of
named error injectors. Errors model documented student/LLM misconceptions (sign errors when
moving terms, forgetting the chain rule, dropping a root, order of operations, ...). Crucially,
an injected error *propagates*: every later step is computed consistently from the wrong
value, which is what fluent-but-wrong tutor output looks like.

Severity: 1 = right final answer, invalid reasoning; 2 = right work, wrong final statement;
3 = wrong result.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass, field

import sympy as sp

from backend.app.symbolic.parser import parse_math
from experiments.benchmark.mathfmt import fmt, lhs_linear, num, signed


@dataclass
class Step:
    desc: str
    math: str


@dataclass
class Solution:
    steps: list[Step]
    final: str  # full final statement ("x = 6", "3x^2 + 2", "x = 2 or x = 3")
    boxed: str  # what goes in \boxed{}
    check: str | None = None  # optional verification line (plain math)


@dataclass
class Instance:
    family: str
    key: tuple  # canonical parameters, used to keep problems disjoint across splits
    question: str
    latex_question: str
    level: str
    correct: Solution
    errors: dict[str, Callable[[], Solution | None]] = field(default_factory=dict)
    severity: dict[str, int] = field(default_factory=dict)


VARS = ["x", "x", "x", "x", "y", "n", "t", "a", "k", "m"]
X = sp.Symbol("x")


def _nz(rng: random.Random, lo: int, hi: int) -> int:
    return rng.choice([i for i in range(lo, hi + 1) if i != 0])


def _slip(rng: random.Random) -> int:
    return rng.choice([-3, -2, -1, 1, 2, 3, 10, -10])


# ---------------------------------------------------------------------------
# Algebra
# ---------------------------------------------------------------------------


def linear(rng: random.Random) -> Instance:
    v = rng.choice(VARS)
    form = rng.choice(["ax+b=c", "ax+b=c", "a(x+b)=c", "ax+b=cx+d", "x/a+b=c"])
    s = _nz(rng, -12, 12)
    errors: dict[str, Callable[[], Solution | None]] = {}
    severity: dict[str, int] = {}

    def finish(steps: list[Step], value, check_lhs: Callable[[sp.Expr], str] | None, rhs_text: str, final_override=None):
        val_txt = num(value, rng, 0.25) if not sp.nsimplify(value).is_Integer else num(value)
        final_val = val_txt if final_override is None else final_override
        check = f"{check_lhs(sp.nsimplify(value))} = {rhs_text}" if check_lhs else None
        return Solution(steps, f"{v} = {final_val}", final_val, check)

    if form == "ax+b=c":
        a, b = rng.randint(2, 9), _nz(rng, -20, 20)
        c = a * s + b
        eq = f"{lhs_linear(a, v, b)} = {c}"
        move = f"Subtract {b} from both sides" if b > 0 else f"Add {-b} to both sides"

        def build(err: str | None = None) -> Solution:
            rhs = c - b
            if err == "sign_error":
                rhs = c + b
            elif err in ("arithmetic_slip", "fake_check"):
                rhs = c - b + _slip(rng)
            shown = rhs + (_slip(rng) if err == "invalid_step_correct_final" else 0)
            steps = [Step(move, f"{a}{v} = {shown}")]
            value = sp.Rational(rhs, a)
            if err == "inverse_op":
                value = sp.Integer(rhs * a)
                steps.append(Step(f"Multiply both sides by {a}", f"{v} = {rhs} * {a} = {num(value)}"))
            else:
                steps.append(Step(f"Divide both sides by {a}", f"{v} = {num(value) if value.is_Integer else f'{rhs}/{a}'}"))
            override = None
            if err == "final_transcription":
                override = num(s + rng.choice([1, -1, 2]) if rng.random() < 0.6 else -s)
            sol = finish(steps, value, lambda val: f"{a}({num(val)}) {signed(str(b))}", str(c), override)
            if err == "fake_check":
                sol.check = f"{a}({num(value)}) {signed(str(b))} = {c}"
            return sol

    elif form == "a(x+b)=c":
        a, b = rng.randint(2, 9), _nz(rng, -9, 9)
        c = a * (s + b)
        eq = f"{a}({lhs_linear(1, v, b)}) = {c}"

        def build(err: str | None = None) -> Solution:
            k = a * b
            if err == "distribution_error":
                k = b
            steps = [Step("Distribute", f"{a}{v} {signed(str(k))} = {c}")]
            rhs = c - k
            if err == "sign_error":
                rhs = c + k
            elif err in ("arithmetic_slip", "fake_check"):
                rhs += _slip(rng)
            shown = rhs + (_slip(rng) if err == "invalid_step_correct_final" else 0)
            steps.append(Step(f"Subtract {k} from both sides" if k > 0 else f"Add {-k} to both sides", f"{a}{v} = {shown}"))
            value = sp.Rational(rhs, a)
            if err == "inverse_op":
                value = sp.Integer(rhs - a)
                steps.append(Step(f"Subtract {a}", f"{v} = {num(value)}"))
            else:
                steps.append(Step(f"Divide both sides by {a}", f"{v} = {num(value) if value.is_Integer else f'{rhs}/{a}'}"))
            override = None
            if err == "final_transcription":
                override = num(s + rng.choice([1, -1, 3]))
            sol = finish(steps, value, lambda val: f"{a}({num(val)} {signed(str(b))})", str(c), override)
            if err == "fake_check":
                sol.check = f"{a}({num(value)} {signed(str(b))}) = {c}"
            return sol

        errors["distribution_error"] = lambda: build("distribution_error")
        severity["distribution_error"] = 3

    elif form == "ax+b=cx+d":
        a, cc = rng.sample(range(2, 10), 2)
        b = _nz(rng, -15, 15)
        d = (a - cc) * s + b
        eq = f"{lhs_linear(a, v, b)} = {lhs_linear(cc, v, d)}"

        def build(err: str | None = None) -> Solution:
            coef = a - cc
            if err == "sign_error":
                coef = a + cc
            steps = [Step(f"Subtract {cc}{v} from both sides", f"{lhs_linear(coef, v, b)} = {d}")]
            rhs = d - b
            if err in ("arithmetic_slip", "fake_check"):
                rhs += _slip(rng)
            shown = rhs + (_slip(rng) if err == "invalid_step_correct_final" else 0)
            steps.append(Step(f"Subtract {b} from both sides" if b > 0 else f"Add {-b} to both sides", f"{lhs_linear(coef, v, 0)} = {shown}"))
            value = sp.Rational(rhs, coef)
            if err == "inverse_op":
                value = sp.Integer(rhs * coef)
                steps.append(Step(f"Multiply both sides by {coef}", f"{v} = {num(value)}"))
            else:
                steps.append(Step(f"Divide both sides by {coef}", f"{v} = {num(value) if value.is_Integer else f'{rhs}/{coef}'}"))
            override = num(s + rng.choice([1, -1, 2])) if err == "final_transcription" else None
            sol = finish(steps, value, lambda val: f"{a}({num(val)}) {signed(str(b))}", f"{cc}({num(value)}) {signed(str(d))}", override)
            if err == "fake_check":
                sol.check = f"{a}({num(value)}) {signed(str(b))} = {cc}({num(value)}) {signed(str(d))}"
            return sol

    else:  # x/a + b = c
        a = rng.randint(2, 6)
        m = _nz(rng, -6, 6)
        s = a * m
        b = _nz(rng, -12, 12)
        c = m + b
        eq = f"{v}/{a} {signed(str(b))} = {c}"

        def build(err: str | None = None) -> Solution:
            rhs = c - b
            if err == "sign_error":
                rhs = c + b
            elif err in ("arithmetic_slip", "fake_check"):
                rhs += _slip(rng)
            shown = rhs + (_slip(rng) if err == "invalid_step_correct_final" else 0)
            steps = [Step(f"Subtract {b} from both sides" if b > 0 else f"Add {-b} to both sides", f"{v}/{a} = {shown}")]
            value = sp.Integer(rhs * a)
            if err == "inverse_op":
                value = sp.Rational(rhs, a)
                steps.append(Step(f"Divide both sides by {a}", f"{v} = {num(value) if value.is_Integer else f'{rhs}/{a}'}"))
            else:
                steps.append(Step(f"Multiply both sides by {a}", f"{v} = {num(value)}"))
            override = num(s + rng.choice([1, -1, a])) if err == "final_transcription" else None
            sol = finish(steps, value, lambda val: f"{num(val)}/{a} {signed(str(b))}", str(c), override)
            if err == "fake_check":
                sol.check = f"{num(value)}/{a} {signed(str(b))} = {c}"
            return sol

    for name, sev in [
        ("sign_error", 3),
        ("arithmetic_slip", 3),
        ("inverse_op", 3),
        ("final_transcription", 2),
        ("invalid_step_correct_final", 1),
        ("fake_check", 3),
    ]:
        errors[name] = (lambda n=name: build(n))
        severity[name] = sev

    phrasing = rng.choice([
        "Solve for {v}: {eq}",
        "Solve {eq}.",
        "Find {v} if {eq}.",
        "What value of {v} satisfies {eq}?",
        "Solve the equation {eq} for {v}.",
    ])
    question = phrasing.format(v=v, eq=eq)
    return Instance(
        "linear", ("linear", form, v, eq), question, question.replace(eq, f"${eq}$"),
        rng.choice(["Pre-Algebra", "Algebra I"]), build(), errors, severity,
    )


def quadratic(rng: random.Random) -> Instance:
    v = rng.choice(VARS[:6])
    V = sp.Symbol(v)
    squares = rng.random() < 0.25
    if squares:
        k = rng.randint(2, 12)
        form = rng.choice(["x^2 = k^2", "x^2 - k^2 = 0"])
        eq = f"{v}^2 = {k * k}" if form == "x^2 = k^2" else f"{v}^2 - {k * k} = 0"

        def build(err: str | None = None) -> Solution:
            steps = []
            if form != "x^2 = k^2":
                steps.append(Step(f"Add {k * k} to both sides", f"{v}^2 = {k * k}"))
            if err == "sqrt_missing_negative":
                steps.append(Step("Take the square root of both sides", f"{v} = {k}"))
                return Solution(steps, f"{v} = {k}", str(k))
            if err == "invalid_step_correct_final":
                steps.append(Step("Divide both sides by 2", f"{v} = {k * k // 2 if k % 2 == 0 else k * k}/2"))
            steps.append(Step("Take the square root of both sides (remember the negative root)", f"{v} = ±{k}"))
            if err == "final_transcription":
                return Solution(steps, f"{v} = {k} or {v} = {-k + 1}", f"{k}, {-k + 1}")
            final = rng.choice([f"{v} = {k} or {v} = {-k}", f"{v} = ±{k}"])
            return Solution(steps, final, f"\\pm {k}")

        names = [("sqrt_missing_negative", 3), ("final_transcription", 2), ("invalid_step_correct_final", 1)]
        key = ("quadratic", "squares", form, k, v)
    else:
        double = rng.random() < 0.12
        r1 = _nz(rng, -9, 9)
        r2 = r1 if double else rng.choice([i for i in range(-9, 10) if i not in (r1,)])
        lead = 1 if rng.random() < 0.8 else rng.choice([2, 3])
        poly = sp.expand(lead * (V - r1) * (V - r2))
        eq = f"{fmt(poly.subs(V, X)).replace('x', v)} = 0"
        roots = sorted({r1, r2})

        def factored(p1: int, p2: int) -> str:
            return f"({lhs_linear(1, v, -p1)})({lhs_linear(1, v, -p2)})"

        def roots_text(rs) -> str:
            rs = sorted(set(rs))
            return " or ".join(f"{v} = {r}" for r in rs)

        def build(err: str | None = None) -> Solution:
            steps = []
            if lead != 1:
                steps.append(Step(f"Divide both sides by {lead}", f"{fmt(sp.expand(poly / lead).subs(V, X)).replace('x', v)} = 0"))
            p1, p2 = r1, r2
            if err == "sign_error_roots":
                p1, p2 = -r1, -r2
            elif err == "factoring_error":
                prod = r1 * r2
                pairs = [(i, prod // i) for i in range(-abs(prod) or -1, abs(prod) + 1) if i != 0 and prod % i == 0 and i + prod // i != r1 + r2]
                if not pairs:
                    return None
                p1, p2 = rng.choice(pairs)
            if err == "invalid_step_correct_final":
                shown = (r1, -r2) if r2 != 0 and -r2 != r1 else (r1 + 1, r2)
            else:
                shown = (p1, p2)
            steps.append(Step("Factor", f"{factored(*shown)} = 0"))
            if p1 != p2:
                steps.append(Step("Set each factor equal to zero", f"{lhs_linear(1, v, -p1)} = 0 or {lhs_linear(1, v, -p2)} = 0"))
            final_roots = [p1, p2]
            if err == "missing_root":
                if r1 == r2:
                    return None
                final_roots = [rng.choice([r1, r2])]
            if err == "final_transcription":
                final_roots = [p1, -p2 if p2 != 0 and -p2 != p1 else p2 + 1]
            final = roots_text(final_roots)
            return Solution(steps, final, ", ".join(str(r) for r in sorted(set(final_roots))))

        names = [("missing_root", 3), ("sign_error_roots", 3), ("factoring_error", 3), ("final_transcription", 2), ("invalid_step_correct_final", 1)]
        key = ("quadratic", tuple(roots), lead, v)
        if {-r1, -r2} == {r1, r2}:
            names = [n for n in names if n[0] != "sign_error_roots"]

    errors = {n: (lambda n=n: build(n)) for n, _ in names}
    severity = dict(names)
    phrasing = rng.choice(["Solve {eq}.", "Solve for {v}: {eq}", "Find all solutions of {eq}.", "Find the roots of {eq}."])
    question = phrasing.format(v=v, eq=eq)
    return Instance("quadratic", key, question, question.replace(eq, f"${eq}$"), rng.choice(["Algebra I", "Algebra II"]), build(), errors, severity)


def evaluate(rng: random.Random) -> Instance:
    form = rng.choice(["a+b*c", "a*(b-c)+d", "a-b^2", "(a+b)/c*d"])
    a, b, c, d = (_nz(rng, -9, 9) for _ in range(4))

    def paren(n: int) -> str:
        return f"({n})" if n < 0 else str(n)

    if form == "a+b*c":
        expr = f"{a} + {paren(b)} * {paren(c)}"
        truth = a + b * c

        def build(err=None):
            prod = b * c
            if err == "order_of_operations":
                s1 = a + b
                return Solution([Step("Work left to right", f"{expr} = {paren(s1)} * {paren(c)} = {s1 * c}")], str(s1 * c), str(s1 * c))
            if err == "sign_error":
                prod = -prod
            if err == "arithmetic_slip":
                prod += _slip(rng)
            shown = prod + (_slip(rng) if err == "invalid_step_correct_final" else 0)
            total = a + prod
            steps = [Step("Multiply first", f"{expr} = {a} + {paren(shown)}"), Step("Then add", f"{a} + {paren(prod)} = {total}")]
            if err == "invalid_step_correct_final":
                steps[1] = Step("Then add", f"{a} + {paren(b * c)} = {a + b * c}")
            final = str(total) if err != "final_transcription" else str(total + rng.choice([1, -1, 10]))
            return Solution(steps, final, final)

        names = [("order_of_operations", 3), ("sign_error", 3), ("arithmetic_slip", 3), ("final_transcription", 2), ("invalid_step_correct_final", 1)]
    elif form == "a*(b-c)+d":
        if b == c:
            c = b + 1
        expr = f"{a}({b} - {paren(c)}) + {paren(d)}"
        truth = a * (b - c) + d

        def build(err=None):
            inner = b - c
            if err == "sign_error":
                inner = b + c
            if err == "arithmetic_slip":
                inner += _slip(rng)
            if err == "order_of_operations":
                val = a * b - c + d
                return Solution([Step("Multiply", f"{expr} = {a * b} - {paren(c)} + {paren(d)} = {val}")], str(val), str(val))
            prod = a * inner
            steps = [Step("Parentheses first", f"{expr} = {a}({inner}) + {paren(d)}"), Step("Multiply", f"{a}({inner}) + {paren(d)} = {prod} + {paren(d)}")]
            total = prod + d
            steps.append(Step("Add", f"{prod} + {paren(d)} = {total}"))
            if err == "invalid_step_correct_final":
                steps[1] = Step("Multiply", f"{a}({inner}) + {paren(d)} = {prod + _slip(rng)} + {paren(d)}")
            final = str(total) if err != "final_transcription" else str(total + rng.choice([1, -1, -10]))
            return Solution(steps, final, final)

        names = [("sign_error", 3), ("arithmetic_slip", 3), ("order_of_operations", 3), ("final_transcription", 2), ("invalid_step_correct_final", 1)]
    elif form == "a-b^2":
        expr = f"{a} - {abs(b)}^2"
        truth = a - b * b

        def build(err=None):
            sq = b * b
            if err == "exponent_error":
                sq = 2 * abs(b)
            if err == "arithmetic_slip":
                sq += _slip(rng)
            if err == "sign_error":
                total = a + sq
                return Solution([Step("Square", f"{expr} = {a} - {b * b}"), Step("Subtract", f"{a} - {b * b} = {total}")], str(total), str(total))
            total = a - sq
            steps = [Step("Square first", f"{expr} = {a} - {sq}"), Step("Subtract", f"{a} - {sq} = {total}")]
            final = str(total) if err != "final_transcription" else str(-total if total != 0 else 1)
            return Solution(steps, final, final)

        names = [("exponent_error", 3), ("arithmetic_slip", 3), ("sign_error", 3), ("final_transcription", 2)]
    else:
        c = rng.choice([2, 3, 4, 5])
        b = c * _nz(rng, -5, 5) - a
        if a + b == 0:
            b += c
        expr = f"({a} + {paren(b)}) / {c} * {paren(d)}"
        truth = sp.Rational(a + b, c) * d

        def build(err=None):
            s1 = a + b
            if err == "arithmetic_slip":
                s1 += c
            q = sp.Rational(s1, c)
            if err == "order_of_operations":
                val = sp.Rational(s1, c * d)
                return Solution([Step("Simplify", f"{expr} = {s1} / ({c} * {paren(d)}) = {num(val)}")], num(val), num(val))
            total = q * d
            steps = [Step("Parentheses", f"{expr} = {s1} / {c} * {paren(d)}"), Step("Divide then multiply", f"{s1} / {c} * {paren(d)} = {num(q)} * {paren(d)} = {num(total)}")]
            final = num(total) if err != "final_transcription" else num(total + 1)
            return Solution(steps, final, final)

        names = [("order_of_operations", 3), ("arithmetic_slip", 3), ("final_transcription", 2)]

    errors = {n: (lambda n=n: build(n)) for n, _ in names}
    phrasing = rng.choice(["Evaluate {e}.", "Compute {e}.", "What is {e}?", "Evaluate: {e}"])
    question = phrasing.format(e=expr)
    inst = Instance("evaluate", ("evaluate", expr), question, question.replace(expr, f"${expr}$"), "Pre-Algebra", build(), errors, dict(names))
    assert sp.nsimplify(truth) == sp.nsimplify(inst.correct.final), (expr, truth, inst.correct.final)
    return inst


def expand(rng: random.Random) -> Instance:
    v = rng.choice(["x", "x", "y", "t"])
    V = sp.Symbol(v)
    square = rng.random() < 0.25
    a = _nz(rng, -9, 9)
    b = a if square else _nz(rng, -9, 9)
    p = 1 if rng.random() < 0.7 else rng.randint(2, 4)
    e1 = p * V + a
    e2 = V + b
    text = (f"({fmt(e1.subs(V, X)).replace('x', v)})^2" if square and p == 1 else f"({fmt(e1.subs(V, X)).replace('x', v)})({fmt(e2.subs(V, X)).replace('x', v)})")
    truth = sp.expand(e1 * (e1 if square and p == 1 else e2))
    def E(e):
        return (fmt(sp.expand(e).subs(V, X)).replace("x", v))

    def build(err=None):
        if err == "foil_missing_middle":
            wrong = (p * V**2 if not square or p != 1 else V**2) + (a * a if square and p == 1 else a * b)
            return Solution([Step("Multiply the first terms and the last terms", f"{text} = {E(wrong)}")], E(wrong), E(wrong))
        middle = (2 * a if square and p == 1 else p * b + a)
        if err == "sign_error":
            middle = -middle if middle != 0 else 2
        if err == "arithmetic_slip":
            middle += rng.choice([1, -1, 2])
        lead = p if not (square and p == 1) else 1
        const = a * a if square and p == 1 else a * b
        result = lead * V**2 + middle * V + const
        cross = f"{fmt(p * b * V).replace('x', v)} {signed(fmt(a * V).replace('x', v))}" if not (square and p == 1) else f"{fmt(a * V).replace('x', v)} {signed(fmt(a * V).replace('x', v))}"
        lead_txt = fmt(lead * V**2).replace("x", v)
        steps = [
            Step("Use FOIL", f"{text} = {lead_txt} {signed(cross)} {signed(str(const))}"),
            Step("Combine like terms", f"{lead_txt} {signed(cross)} {signed(str(const))} = {E(result)}"),
        ]
        if err == "invalid_step_correct_final":
            steps[1] = Step("Combine like terms", f"{lead_txt} {signed(cross)} {signed(str(const))} = {E(result + V)}")
            steps.append(Step("So", f"{text} = {E(result)}"))
        final = E(result) if err != "final_transcription" else E(result + rng.choice([1, -1]))
        return Solution(steps, final, final)

    names = [("foil_missing_middle", 3), ("sign_error", 3), ("arithmetic_slip", 3), ("final_transcription", 2), ("invalid_step_correct_final", 1)]
    errors = {n: (lambda n=n: build(n)) for n, _ in names}
    phrasing = rng.choice(["Expand {e}.", "Expand and simplify: {e}", "Simplify {e}."])
    question = phrasing.format(e=text)
    inst = Instance("expand", ("expand", text), question, question.replace(text, f"${text}$"), "Algebra I", build(), errors, dict(names))
    assert sp.expand(parse_math(inst.correct.final, {v}) - truth) == 0, (text, inst.correct.final)
    return inst


def system(rng: random.Random) -> Instance:
    v1, v2 = rng.choice([("x", "y"), ("x", "y"), ("x", "y"), ("a", "b"), ("m", "n")])
    sx, sy = _nz(rng, -8, 8), _nz(rng, -8, 8)
    a1, a2 = rng.randint(1, 5), rng.randint(1, 5)
    b1 = rng.randint(1, 5)
    b2 = -b1
    c1, c2 = a1 * sx + b1 * sy, a2 * sx + b2 * sy
    eq1 = f"{lhs_linear(a1, v1, 0)} + {lhs_linear(b1, v2, 0)} = {c1}"
    eq2 = f"{lhs_linear(a2, v1, 0)} - {lhs_linear(b1, v2, 0)} = {c2}"

    def build(err=None):
        sum_a, sum_c = a1 + a2, c1 + c2
        if err in ("arithmetic_slip", "fake_check"):
            sum_c += sum_a * rng.choice([1, -1])
        xv = sp.Rational(sum_c, sum_a)
        steps = [Step(f"Add the two equations to eliminate {v2}", f"{lhs_linear(sum_a, v1, 0)} = {sum_c}"), Step(f"Divide by {sum_a}", f"{v1} = {num(xv)}")]
        rhs = c1 - a1 * xv
        if err == "back_substitution_error":
            rhs = c1 + a1 * xv
        sub = a1 * xv
        sub_txt = f"({num(sub)})" if sub < 0 else num(sub)
        steps.append(Step("Substitute into the first equation", f"{lhs_linear(b1, v2, 0)} = {c1} - {sub_txt} = {num(rhs)}"))
        yv = rhs / b1
        if b1 != 1:
            steps.append(Step(f"Divide by {b1}", f"{v2} = {num(yv)}"))
        xs, ys = num(xv), num(yv)
        if err == "swapped_values":
            if xv == yv:
                return None
            xs, ys = ys, xs
        if err == "final_transcription":
            ys = num(yv + 1)
        sol = Solution(steps, f"{v1} = {xs}, {v2} = {ys}", f"({xs}, {ys})")
        if err == "fake_check":
            sol.check = f"{a1}({xs}) + {b1}({ys}) = {c1}"
        else:
            sol.check = f"{a1}({xs}) + {b1}({ys}) = {num(a1 * sp.nsimplify(xs) + b1 * sp.nsimplify(ys))}"
        return sol

    names = [("arithmetic_slip", 3), ("back_substitution_error", 3), ("swapped_values", 3), ("final_transcription", 2), ("fake_check", 3)]
    errors = {n: (lambda n=n: build(n)) for n, _ in names}
    phrasing = rng.choice(["Solve the system: {e1} and {e2}.", "Solve the system of equations {e1}, {e2}.", "Find {v1} and {v2} if {e1} and {e2}."])
    question = phrasing.format(e1=eq1, e2=eq2, v1=v1, v2=v2)
    return Instance("system", ("system", eq1, eq2), question, question.replace(eq1, f"${eq1}$").replace(eq2, f"${eq2}$"), "Algebra I", build(), errors, dict(names))


# ---------------------------------------------------------------------------
# Calculus
# ---------------------------------------------------------------------------


def _deriv_terms(rng: random.Random) -> list[tuple[sp.Expr, str, dict[str, sp.Expr]]]:
    """(term, rule description, {error_type: wrong derivative})."""
    a = _nz(rng, -9, 9)
    n = rng.randint(2, 6)
    k = rng.randint(2, 5)
    b, c = rng.randint(1, 5), _nz(rng, -6, 6)
    bank = [
        (a * X**n, "Power rule", {"power_rule_error": a * n * X**n, "coefficient_error": a * X ** (n - 1)}),
        (a * sp.sin(k * X), "Chain rule", {"chain_rule_omitted": a * sp.cos(k * X), "trig_sign_error": -a * k * sp.cos(k * X)}),
        (a * sp.cos(k * X), "Chain rule", {"chain_rule_omitted": -a * sp.sin(k * X), "trig_sign_error": a * k * sp.sin(k * X)}),
        (a * sp.exp(k * X), "Chain rule", {"chain_rule_omitted": a * sp.exp(k * X)}),
        (a * sp.log(k * X), "Log rule with chain rule", {"chain_rule_misapplied": a * k / X}),
        ((b * X + c) ** n, "Chain rule", {"chain_rule_omitted": n * (b * X + c) ** (n - 1)} if b != 1 else {"power_rule_error": n * (b * X + c) ** n}),
        (X**n * sp.exp(X), "Product rule", {"product_rule_error": n * X ** (n - 1) * sp.exp(X)}),
        (X * sp.sin(X), "Product rule", {"product_rule_error": sp.cos(X)}),
    ]
    first = rng.choice(bank)
    terms = [first]
    if rng.random() < 0.6:
        m = rng.randint(1, 4)
        coef = _nz(rng, -9, 9)
        extra = coef * X**m
        if (extra / first[0]).free_symbols:  # not a multiple of the first term
            # d/dx(3x) = 3x is the m = 1 version of "forgot to lower the power".
            errs = {"power_rule_error": coef * m * X**m}
            terms.append((extra, "Power rule", errs))
    if rng.random() < 0.3:
        const = _nz(rng, -9, 9)
        terms.append((sp.Integer(const), "Constant rule", {"constant_not_dropped": sp.Integer(const)}))
    return terms


def derivative(rng: random.Random) -> Instance:
    terms = _deriv_terms(rng)
    f = sum(t for t, _, _ in terms)
    if f.is_number:
        return derivative(rng)
    derivs = [sp.diff(t, X) for t, _, _ in terms]
    truth = sp.diff(f, X)
    ftxt = fmt(f)
    func = rng.choice(["f(x)", "y"])
    prime = "f'(x)" if func == "f(x)" else "dy/dx"

    def build(err=None):
        ds = list(derivs)
        if err in ("final_transcription", "invalid_step_correct_final"):
            pass
        elif err is not None:
            idx = [i for i, (_, _, e) in enumerate(terms) if err in e]
            if not idx:
                return None
            i = rng.choice(idx)
            ds[i] = terms[i][2][err]
        shown = list(ds)
        if err == "invalid_step_correct_final":
            options = [(i, w) for i, (_, _, e) in enumerate(terms) for w in e.values() if sp.simplify(w - derivs[i]) != 0]
            if not options:
                return None
            i, wrong = rng.choice(options)
            shown[i] = wrong
        steps = []
        if len(terms) > 1:
            steps.append(Step("Differentiate term by term", f"{prime} = " + " + ".join(f"d/dx[{fmt(t)}]" for t, _, _ in terms)))
        for (t, rule, _), d in zip(terms, shown, strict=True):
            steps.append(Step(rule, f"d/dx[{fmt(t)}] = {fmt(d)}"))
        total = sp.Add(*ds)
        if err == "final_transcription":
            total = total + rng.choice([1, -1, 2]) * X ** rng.randint(0, 2)
        if sp.simplify(total - truth) == 0 and err not in (None, "invalid_step_correct_final"):
            return None
        final = fmt(total)
        steps.append(Step("Combine", f"{prime} = {final}"))
        return Solution(steps, final, final)

    names = [*sorted({e for _, _, errs in terms for e in errs}), "final_transcription", "invalid_step_correct_final"]
    severity = {n: (2 if n == "final_transcription" else 1 if n == "invalid_step_correct_final" else 3) for n in names}
    errors = {n: (lambda n=n: build(n)) for n in names}
    phrasing = rng.choice([
        ("Find the derivative of f(x) = {f}.", "Find the derivative of $f(x) = {fl}$."),
        ("Differentiate {f} with respect to x.", "Differentiate ${fl}$ with respect to $x$."),
        ("What is d/dx [{f}]?", "What is $\\frac{{d}}{{dx}}\\left[{fl}\\right]$?"),
        ("Compute f'(x) if f(x) = {f}.", "Compute $f'(x)$ if $f(x) = {fl}$."),
        ("Find dy/dx for y = {f}.", "Find $dy/dx$ for $y = {fl}$."),
    ])
    return Instance("derivative", ("derivative", ftxt), phrasing[0].format(f=ftxt), phrasing[1].format(fl=fmt(f, "latex")), "Calculus", build(), errors, severity)


def integral(rng: random.Random) -> Instance:
    a = _nz(rng, -9, 9)
    n = rng.randint(0, 5)
    k = rng.randint(2, 5)
    bank = [
        (a * X**n, {"forgot_divide": a * X ** (n + 1) if n else None, "differentiated_instead": a * n * X ** (n - 1) if n else None}),
        (a * sp.cos(k * X), {"chain_factor_error": a * k * sp.sin(k * X), "trig_sign_error": -a * sp.sin(k * X) / k}),
        (a * sp.sin(k * X), {"chain_factor_error": -a * k * sp.cos(k * X), "trig_sign_error": a * sp.cos(k * X) / k}),
        (a * sp.exp(k * X), {"chain_factor_error": a * k * sp.exp(k * X)}),
        (a / X, {"differentiated_instead": -a / X**2}),
    ]
    first = rng.choice(bank)
    terms = [(first[0], {k_: v for k_, v in first[1].items() if v is not None})]
    if rng.random() < 0.6:
        m = rng.randint(1, 4)
        coef = _nz(rng, -9, 9)
        if sp.simplify(coef * X**m / first[0]).free_symbols:
            terms.append((coef * X**m, {"forgot_divide": coef * X ** (m + 1)}))
    f = sum(t for t, _ in terms)
    antis = [sp.integrate(t, X) for t, _ in terms]
    with_c = rng.random() < 0.9

    def show(expr):
        return fmt(expr).replace("ln(x)", "ln|x|")

    def build(err=None):
        fs = list(antis)
        if err not in (None, "final_transcription", "invalid_step_correct_final"):
            idx = [i for i, (_, e) in enumerate(terms) if err in e]
            if not idx:
                return None
            i = rng.choice(idx)
            fs[i] = terms[i][1][err]
        shown = list(fs)
        if err == "invalid_step_correct_final":
            options = [(i, w) for i, (_, e) in enumerate(terms) for w in e.values() if sp.simplify(w - antis[i]) != 0]
            if not options:
                return None
            i, wrong = rng.choice(options)
            shown[i] = wrong
        steps = [Step("Integrate term by term", f"∫ {fmt(t)} dx = {show(F)}") for (t, _), F in zip(terms, shown, strict=True)]
        total = sp.Add(*fs)
        if err == "final_transcription":
            total = total + rng.choice([1, 2, -1]) * X ** rng.randint(1, 2)
        final = show(total) + (" + C" if with_c else "")
        steps.append(Step("Add the constant of integration", f"F(x) = {final}"))
        return Solution(steps, final, final)

    names = [*sorted({e for _, errs in terms for e in errs}), "final_transcription", "invalid_step_correct_final"]
    severity = {n: (2 if n == "final_transcription" else 1 if n == "invalid_step_correct_final" else 3) for n in names}
    errors = {n: (lambda n=n: build(n)) for n in names}
    ftxt = fmt(f)
    phrasing = rng.choice([
        ("Find ∫ ({f}) dx.", "Find $\\int \\left({fl}\\right)\\,dx$."),
        ("Compute the integral of {f} with respect to x.", "Compute the integral of ${fl}$ with respect to $x$."),
        ("Find the antiderivative of {f}.", "Find the antiderivative of ${fl}$."),
        ("Evaluate ∫ {f} dx.", "Evaluate $\\int {fl} \\, dx$."),
    ])
    return Instance("integral", ("integral", ftxt), phrasing[0].format(f=ftxt), phrasing[1].format(fl=fmt(f, "latex")), "Calculus", build(), errors, severity)


def definite_integral(rng: random.Random) -> Instance:
    a, n = _nz(rng, -6, 6), rng.randint(0, 3)
    f = a * X**n
    if rng.random() < 0.5:
        f += _nz(rng, -5, 5) * X ** rng.choice([m for m in range(0, 3) if m != n])
    lo = rng.randint(-3, 2)
    hi = rng.randint(lo + 1, 4)
    F = sp.integrate(f, X)
    truth = F.subs(X, hi) - F.subs(X, lo)

    def build(err=None):
        G = F
        if err == "antiderivative_error":
            G = sum(t.as_coeff_Mul()[0] * X ** (sp.degree(t, X) + 1) for t in sp.Add.make_args(f))
        Fh, Fl = G.subs(X, hi), G.subs(X, lo)
        steps = [Step("Find an antiderivative", f"F(x) = {fmt(G)}")]
        if err == "upper_only":
            val = Fh
            steps.append(Step("Evaluate at the upper limit", f"F({hi}) = {num(Fh)}"))
        elif err == "bounds_swapped":
            val = Fl - Fh
            steps.append(Step("Evaluate F at the limits", f"F({lo}) - F({hi}) = {num(Fl)} - ({num(Fh)}) = {num(val)}"))
        else:
            val = Fh - Fl
            if err == "arithmetic_slip":
                val = val + rng.choice([1, -1, 2])
            steps.append(Step("Evaluate F at the limits", f"F({hi}) - F({lo}) = {num(Fh)} - ({num(Fl)}) = {num(val)}"))
        if err not in (None,) and sp.nsimplify(val) == sp.nsimplify(truth):
            return None
        final = num(val, rng, 0.2)
        if err == "final_transcription":
            final = num(val + 1)
        return Solution(steps, final, final)

    names = [("antiderivative_error", 3), ("upper_only", 3), ("bounds_swapped", 3), ("arithmetic_slip", 3), ("final_transcription", 2)]
    if lo == 0:
        names = [x for x in names if x[0] != "upper_only"]
    errors = {n: (lambda n=n: build(n)) for n, _ in names}
    ftxt, fl = fmt(f), fmt(f, "latex")
    q, lq = rng.choice([
        (f"Evaluate ∫_{lo}^{hi} ({ftxt}) dx.", f"Evaluate $\\int_{{{lo}}}^{{{hi}}} \\left({fl}\\right) dx$."),
        (f"Compute the integral of {ftxt} from {lo} to {hi}.", f"Compute the integral of ${fl}$ from ${lo}$ to ${hi}$."),
        (f"Find the definite integral of {ftxt} from x = {lo} to x = {hi}.", f"Find $\\int_{{{lo}}}^{{{hi}}} {fl}\\,dx$."),
    ])
    return Instance("definite_integral", ("definite", ftxt, lo, hi), q, lq, "Calculus", build(), errors, dict(names))


def limit(rng: random.Random) -> Instance:
    form = rng.choice(["direct", "removable", "infinity", "trig"])
    if form == "direct":
        a = _nz(rng, -4, 4)
        p = _nz(rng, -5, 5) * X**2 + _nz(rng, -9, 9) * X + _nz(rng, -9, 9)
        expr, point, truth = p, a, p.subs(X, a)

        def build(err=None):
            val = truth + (_slip(rng) if err == "arithmetic_slip" else 0)
            final = num(val) if err != "final_transcription" else num(val + 1)
            return Solution([Step("The function is a polynomial, so substitute directly", f"{fmt(p).replace('x', f'({a})')} = {num(val)}")], final, final)

        names = [("arithmetic_slip", 3), ("final_transcription", 2)]
    elif form == "removable":
        c = _nz(rng, -6, 6)
        expr, point, truth = (X**2 - c * c) / (X - c), c, 2 * c

        def build(err=None):
            if err == "zero_over_zero_dne":
                return Solution([Step("Substitute directly", f"({c}^2 - {c * c})/({c} - {c}) = 0/0")], "the limit does not exist", "\\text{DNE}")
            steps = [Step("Factor the numerator and cancel", f"(x^2 - {c * c})/({lhs_linear(1, 'x', -c)}) = ({lhs_linear(1, 'x', -c)})({lhs_linear(1, 'x', c)})/({lhs_linear(1, 'x', -c)}) = {lhs_linear(1, 'x', c)}")]
            val = 2 * c if err != "sign_error" else 0
            if err == "sign_error":
                steps[0] = Step("Factor the numerator and cancel", f"(x^2 - {c * c})/({lhs_linear(1, 'x', -c)}) = {lhs_linear(1, 'x', -c)}")
            steps.append(Step(f"Substitute x = {c}", f"{num(val)}"))
            final = num(val) if err != "final_transcription" else num(val + rng.choice([1, -1]))
            return Solution(steps, final, final)

        names = [("zero_over_zero_dne", 3), ("sign_error", 3), ("final_transcription", 2)]
    elif form == "infinity":
        p, s = _nz(rng, -9, 9), rng.randint(1, 9)
        q, t = _nz(rng, -9, 9), _nz(rng, -9, 9)
        expr, point, truth = (p * X**2 + q * X) / (s * X**2 + t), sp.oo, sp.Rational(p, s)

        def build(err=None):
            if err == "claims_infinity":
                return Solution([Step("The numerator grows without bound", "x^2 -> oo")], "∞", "\\infty")
            val = sp.Rational(p, s) if err != "wrong_leading_ratio" else sp.Rational(s, p)
            if err == "wrong_leading_ratio" and val == truth:
                return None
            steps = [Step("Divide numerator and denominator by x^2", f"({p} + {q}/x)/({s} + {t}/x^2)"), Step("As x grows, the terms with x in the denominator vanish", f"{p}/{s} = {num(sp.Rational(p, s))}" if err != "wrong_leading_ratio" else f"{s}/{p} = {num(val)}")]
            return Solution(steps, num(val), num(val))

        names = [("wrong_leading_ratio", 3), ("claims_infinity", 3)]
    else:
        k = rng.randint(2, 9)
        expr, point, truth = sp.sin(k * X) / X, 0, sp.Integer(k)

        def build(err=None):
            if err == "forgot_factor":
                return Solution([Step("Use the standard limit sin(u)/u -> 1", "sin(x)/x -> 1")], "1", "1")
            if err == "zero_over_zero_dne":
                return Solution([Step("Substitute x = 0", "sin(0)/0 = 0/0")], "the limit does not exist", "\\text{DNE}")
            return Solution([Step("Rewrite", f"sin({k}x)/x = {k} * sin({k}x)/({k}x)"), Step("Since sin(u)/u -> 1 as u -> 0, the limit is", f"{k} * 1 = {k}")], str(k), str(k))

        names = [("forgot_factor", 3), ("zero_over_zero_dne", 3)]

    errors = {n: (lambda n=n: build(n)) for n, _ in names}
    if form == "trig":
        etxt = f"sin({k}x)/x"
    else:
        num_, den = sp.fraction(sp.together(expr))
        num_, den = sp.expand(num_), sp.expand(den)
        etxt = f"({fmt(num_)})/({fmt(den)})" if den != 1 else f"({fmt(num_)})"
    pt = "oo" if point == sp.oo else str(point)
    ptl = "\\infty" if point == sp.oo else str(point)
    phrasing = rng.choice([
        ("Evaluate lim_{{x->{p}}} {e}.", "Evaluate $\\lim_{{x \\to {pl}}} {el}$."),
        ("Find the limit of {e} as x approaches {p}.", "Find the limit of ${el}$ as $x \\to {pl}$."),
    ])
    question = phrasing[0].format(p="∞" if pt == "oo" else pt, e=etxt)
    latex_q = phrasing[1].format(pl=ptl, el=fmt(etxt, "latex"))
    return Instance("limit", ("limit", form, etxt, pt), question, latex_q, "Calculus", build(), errors, dict(names))


FAMILIES: dict[str, Callable[[random.Random], Instance]] = {
    "linear": linear,
    "quadratic": quadratic,
    "evaluate": evaluate,
    "expand": expand,
    "system": system,
    "derivative": derivative,
    "integral": integral,
    "definite_integral": definite_integral,
    "limit": limit,
}
