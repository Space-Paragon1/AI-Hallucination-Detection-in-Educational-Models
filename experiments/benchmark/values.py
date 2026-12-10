"""Value problems: questions whose answer is one number computed from the question (v1.3 family set).

A separate evaluation set for ``backend/app/symbolic/value.py``; HG-Bench and the inequality set are not
changed. Eight families, each with the errors students and tutor models make on them:

- ``gcd_lcm``: greatest common factor / least common multiple. Errors: the other one of the two, the
  product a*b for the lcm, a common factor that is not the greatest, a wrong prime factorization.
- ``remainder``: remainders of powers and last digits. Errors: the cycle position off by one, reducing
  the exponent modulo the wrong number.
- ``divisors``: number of positive divisors, sum of the distinct prime factors. Errors: forgetting the
  "+1" on each exponent, adding instead of multiplying, counting a prime twice, counting 1 as a prime.
- ``solution_goal``: the sum / product / positive difference / largest of the solutions of a
  quadratic, the number of real solutions of a cubic. Errors: Vieta sign errors, using one root,
  signed difference, dividing by x and losing x = 0.
- ``expression_goal``: "If 3x + 7 = 22, what is 2x - 1?", "If x + y = 10 and x - y = 4, what is the
  product of x and y?". Errors: a sign error solving, answering x instead of the expression, the sum
  instead of the product.
- ``function_value``: f(k) for a quadratic, f(g(k)) for linear f and g. Errors: (-k)^2 read as -k^2,
  (ak)^2 for a*k^2, composing in the wrong order.
- ``extreme_value``: the minimum / maximum of a quadratic. Errors: the vertex at -h, the x-coordinate
  instead of the value.
- ``counting``: arrangements of the letters of a word, people in a row or around a table, committees,
  distinct offices. Errors: n! without dividing by repeated letters, dividing for only one letter, a
  circle counted as a row, dividing by reflections that the question does not identify, order counted
  when it does not matter (and the reverse), offices that one person may hold twice.

As in HG-Bench, every family has a severity-1 error (an invalid step, right final answer) and a
severity-2 error (right work, wrong final statement), except the modular families: their steps are
congruences, which the verifier deliberately does not read as arithmetic.

Run: ``python -m experiments.benchmark.values`` (deterministic for a given --seed).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import sympy as sp

from experiments.benchmark.families import Instance, Solution, Step, _nz, _slip
from experiments.benchmark.mathfmt import fmt
from experiments.benchmark.render import ID_STYLES, render

OUT_DIR = Path("data/values")
X = sp.Symbol("x")


def _factor_text(n: int) -> str:
    parts = [f"{p}^{e}" if e > 1 else str(p) for p, e in sorted(sp.factorint(n).items())]
    return " * ".join(parts)


def _poly(expr) -> str:
    return fmt(sp.expand(expr))


def _instance(family, key, question, latex_question, build, names, level="Algebra I") -> Instance:
    errors: dict[str, Callable[[], Solution | None]] = {n: (lambda n=n: build(n)) for n, _ in names}
    return Instance(family, key, question, latex_question, level, build(None), errors, dict(names))


def _final(value, rng: random.Random, noun: str) -> str:
    v = str(value)
    return rng.choice([v, v, f"the {noun} is {v}"])


def _sol(steps: list[Step], value, rng: random.Random, noun: str) -> Solution:
    return Solution(steps, _final(value, rng, noun), str(value))


# ---------------------------------------------------------------------------
# Families
# ---------------------------------------------------------------------------


def gcd_lcm(rng: random.Random) -> Instance:
    g = rng.choice([2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 15, 18, 21])
    m, n = rng.sample([k for k in range(2, 16)], 2)
    if math.gcd(m, n) != 1:
        m, n = (m, n + 1) if math.gcd(m, n + 1) == 1 and n + 1 != m else (2, 3)
    a, b = g * m, g * n
    gcd, lcm = math.gcd(a, b), math.lcm(a, b)
    want = rng.choice(["gcd", "lcm"])
    noun = "greatest common factor" if want == "gcd" else "least common multiple"
    q_gcd = rng.choice(["Find the greatest common factor of {a} and {b}.", "What is the greatest common divisor of {a} and {b}?",
                        "What is the GCD of {a} and {b}?"])
    q_lcm = rng.choice(["Find the least common multiple of {a} and {b}.", "What is the least common multiple of {a} and {b}?",
                        "What is the LCM of {a} and {b}?"])
    question = (q_gcd if want == "gcd" else q_lcm).format(a=a, b=b)
    truth = gcd if want == "gcd" else lcm
    key = ("gcd_lcm", want, min(a, b), max(a, b))

    def build(err: str | None) -> Solution | None:
        fa, fb = _factor_text(a), _factor_text(b)
        shown_a = fa
        if err in ("factor_slip", "invalid_step_correct_final"):
            p = min(sp.factorint(a))
            wrong = a * p
            shown_a = _factor_text(wrong)
        steps = [Step(f"Factor {a}", f"{a} = {shown_a}"), Step(f"Factor {b}", f"{b} = {fb}")]
        value = truth
        if err == "swapped":
            value = lcm if want == "gcd" else gcd
        elif err == "product":
            if want != "lcm" or gcd == 1:
                return None
            steps.append(Step("Multiply the two numbers", f"{a} * {b} = {a * b}"))
            return _sol(steps, a * b, rng, noun)
        elif err == "common_not_greatest":
            if want != "gcd" or sp.isprime(gcd):
                return None
            value = gcd // min(sp.factorint(gcd))
        elif err == "factor_slip":
            wrong_a = a * sorted(sp.factorint(a))[0]
            value = math.gcd(wrong_a, b) if want == "gcd" else math.lcm(wrong_a, b)
            if value == truth:
                return None
        rule = "Take the lowest power of each common prime" if (want == "gcd") != (err == "swapped") else "Take the highest power of each prime"
        shown = value if err != "final_transcription" else truth
        composite = shown > 1 and not sp.isprime(shown)
        steps.append(Step(rule, f"{_factor_text(shown)} = {shown}" if composite else str(shown)))
        if err == "final_transcription":
            value = truth + rng.choice([-2, -1, 1, 2])
            if value <= 0:
                value = truth + 1
        return _sol(steps, value, rng, noun)

    names = [("swapped", 3), ("product", 3), ("common_not_greatest", 3), ("factor_slip", 3),
             ("final_transcription", 2), ("invalid_step_correct_final", 1)]
    return _instance("gcd_lcm", key, question, question, build, names, level="Pre-Algebra")


def remainder(rng: random.Random) -> Instance:
    want = rng.choice(["remainder", "units"])
    if want == "remainder":
        m = rng.choice([3, 4, 5, 6, 7, 8, 9, 11, 13])
        base = rng.choice([b for b in range(2, 13) if math.gcd(b, m) == 1 and b % m != 1])
        e = rng.randint(20, 150)
        mod = m
        question = rng.choice(["What is the remainder when {b}^{e} is divided by {m}?", "Find the remainder when {b}^{e} is divided by {m}."]).format(b=base, e=e, m=m)
        latex = question.replace(f"{base}^{e}", f"${base}^{{{e}}}$")
        noun = "remainder"
    else:
        mod = 10
        base = rng.choice([b for b in range(12, 99) if b % 10 not in (0, 1, 5, 6)])
        e = rng.randint(10, 300)
        question = rng.choice(["Find the units digit of {b}^{e}.", "What is the units digit of {b}^{e}?", "What is the ones digit of {b}^{e}?"]).format(b=base, e=e)
        latex = question.replace(f"{base}^{e}", f"${base}^{{{e}}}$")
        noun = "units digit"
    residues, cur = [], 1
    while True:
        cur = cur * base % mod
        residues.append(cur)
        if cur == 1 or len(residues) > mod:
            break
    period = len(residues) if residues[-1] == 1 else None
    if period is None:
        # Last digits of 2, 3, 4, 7, 8, 9 always cycle back to the base digit; use that period.
        d = base % mod
        residues, cur = [d], d
        while True:
            cur = cur * d % mod
            if cur == d:
                break
            residues.append(cur)
        period = len(residues)
    truth = pow(base, e, mod)
    key = ("remainder", want, base, e, mod)

    def build(err: str | None) -> Solution | None:
        r = e % period
        idx = (r - 1) % period
        steps = [
            Step(f"The powers of {base} repeat every {period} steps" + (" modulo " + str(mod) if want == "remainder" else " in the last digit"),
                 "cycle " + ", ".join(str(r) for r in residues)),
            Step(f"Divide the exponent by {period}", f"{e} = {period} * {e // period} + {r}"),
        ]
        value = truth
        if err == "cycle_off_by_one":
            value = residues[(idx + rng.choice([1, -1])) % period]
        elif err == "exponent_mod_wrong":
            value = pow(base, e % mod if e % mod else mod, mod)
        if err in ("cycle_off_by_one", "exponent_mod_wrong") and value == truth:
            return None
        if err == "final_transcription":
            value = (truth + rng.choice([1, 2, 3])) % mod
        return _sol(steps, value, rng, noun)

    names = [("cycle_off_by_one", 3), ("exponent_mod_wrong", 3), ("final_transcription", 2)]
    return _instance("remainder", key, question, latex, build, names, level="Algebra I")


def divisors(rng: random.Random) -> Instance:
    primes = sorted(rng.sample([2, 3, 5, 7, 11, 13], rng.choice([2, 3])))
    exps = [rng.randint(1, 3) for _ in primes]
    n = math.prod(p**k for p, k in zip(primes, exps, strict=True))
    if n > 5000:
        exps = [1] * len(primes)
        n = math.prod(primes)
    want = rng.choice(["count", "prime_sum"])
    fact = _factor_text(n)
    if want == "count":
        question = rng.choice(["How many positive divisors does {n} have?", "How many positive factors does {n} have?",
                               "What is the number of positive divisors of {n}?"]).format(n=n)
        truth = math.prod(k + 1 for k in exps)
        noun = "number of divisors"
    else:
        question = rng.choice(["What is the sum of the distinct prime factors of {n}?", "Find the sum of the distinct prime factors of {n}."]).format(n=n)
        truth = sum(primes)
        noun = "sum"
    key = ("divisors", want, n)

    def build(err: str | None) -> Solution | None:
        shown_fact = fact
        if err == "invalid_step_correct_final":
            shown_fact = _factor_text(n * primes[0])
        steps = [Step(f"Factor {n}", f"{n} = {shown_fact}")]
        if want == "count":
            plus = " * ".join(f"({k} + 1)" for k in exps)
            value = truth
            if err == "no_plus_one":
                value = math.prod(exps)
                steps.append(Step("Multiply the exponents", f"{' * '.join(map(str, exps))} = {value}"))
            elif err == "sum_instead":
                value = sum(k + 1 for k in exps)
                steps.append(Step("Add one to each exponent and add", f"{' + '.join(f'({k} + 1)' for k in exps)} = {value}"))
            else:
                steps.append(Step("Add one to each exponent and multiply", f"{plus} = {truth}"))
            if err in ("double_count", "include_one"):
                return None
        else:
            value = truth
            if err == "double_count":
                if max(exps) == 1:
                    return None
                value = sum(p * k for p, k in zip(primes, exps, strict=True))
                steps.append(Step("Add the prime factors", " + ".join(str(p) for p, k in zip(primes, exps, strict=True) for _ in range(k)) + f" = {value}"))
            elif err == "include_one":
                value = truth + 1
                steps.append(Step("Add the factors", "1 + " + " + ".join(map(str, primes)) + f" = {value}"))
            else:
                steps.append(Step("Add the distinct primes", " + ".join(map(str, primes)) + f" = {truth}"))
            if err in ("no_plus_one", "sum_instead"):
                return None
        if err == "final_transcription":
            value = truth + rng.choice([-1, 1, 2])
        return _sol(steps, value, rng, noun)

    names = [("no_plus_one", 3), ("sum_instead", 3), ("double_count", 3), ("include_one", 3),
             ("final_transcription", 2), ("invalid_step_correct_final", 1)]
    return _instance("divisors", key, question, question, build, names, level="Pre-Algebra")


def solution_goal(rng: random.Random) -> Instance:
    want = rng.choice(["sum", "product", "difference", "largest", "count"])
    r1, r2 = rng.sample([k for k in range(-9, 10) if k != 0], 2)
    a = rng.choice([1, 1, 1, 2, -1, 3])
    if want == "count":
        expr = sp.expand(X * (X - r1) * (X - r2))
        eq = f"{_poly(expr)} = 0"
        question = rng.choice(["How many real solutions does {e} have?", "How many different values of x satisfy {e}?"]).format(e=eq)
        truth = 3
    else:
        expr = sp.expand(a * (X - r1) * (X - r2))
        eq = f"{_poly(expr)} = 0"
        phr = {
            "sum": ["What is the sum of the solutions of {e}?", "Find the sum of the roots of {e}.", "What is the sum of all values of x that satisfy {e}?"],
            "product": ["What is the product of the solutions of {e}?", "Find the product of the roots of {e}."],
            "difference": ["What is the positive difference between the solutions of {e}?"],
            "largest": ["What is the largest solution of {e}?", "Find the greatest value of x that satisfies {e}."],
        }[want]
        question = rng.choice(phr).format(e=eq)
        truth = {"sum": r1 + r2, "product": r1 * r2, "difference": abs(r1 - r2), "largest": max(r1, r2)}[want]
    latex = question.replace(eq, f"${eq}$")
    lo, hi = sorted([r1, r2])
    key = ("solution_goal", want, a, r1 + r2, r1 * r2)
    noun = {"sum": "sum", "product": "product", "difference": "difference", "largest": "largest solution", "count": "number of solutions"}[want]

    def factored(p, q) -> str:
        lead = "" if a == 1 else ("-" if a == -1 else str(a))
        return f"{lead}({_poly(X - p)})({_poly(X - q)}) = 0"

    def build(err: str | None) -> Solution | None:
        p, q = r1, r2
        if err == "root_sign":
            p, q = -r1, -r2
        if want == "count":
            if err == "divide_by_x":
                steps = [Step("Divide by x", f"{_poly((X - r1) * (X - r2))} = 0"), Step("Factor", f"({_poly(X - r1)})({_poly(X - r2)}) = 0"),
                         Step("Solve", f"x = {r1} or x = {r2}")]
                return _sol(steps, 2, rng, noun)
            if err not in (None, "final_transcription", "invalid_step_correct_final"):
                return None
            steps = [Step("Factor out x", f"x({_poly((X - r1) * (X - r2))}) = 0"),
                     Step("Factor the quadratic", f"x({_poly(X - r1)})({_poly(X - r2)}) = 0"),
                     Step("Solve", f"x = 0 or x = {r1} or x = {r2}")]
            if err == "invalid_step_correct_final":
                steps[2] = Step("Solve", f"x = 0 or x = {r1 + 1 if r1 + 1 not in (0, r2) else r1 - 1} or x = {r2}")
            value = 4 if err == "final_transcription" else 3
            return _sol(steps, value, rng, noun)
        if err == "divide_by_x":
            return None
        steps = [Step("Factor", factored(p, q)), Step("Solve", f"x = {p} or x = {q}")]
        if err == "invalid_step_correct_final":
            steps[1] = Step("Solve", f"x = {p} or x = {q + (1 if q + 1 != p else -1)}")
        if err == "one_root":
            if want in ("largest",):
                return None
            steps = [Step("Factor", factored(p, q)), Step("Solve", f"x = {p}")]
            value = {"sum": p, "product": p, "difference": abs(p)}[want]
            if value == truth:
                return None
            return _sol(steps, value, rng, noun)
        if err == "vieta_sign":
            if want not in ("sum", "product"):
                return None
            coeffs = sp.Poly(expr, X).all_coeffs()
            if want == "sum":
                value = sp.Rational(coeffs[1], coeffs[0])
                steps = [Step("By Vieta's formulas the sum of the roots is b/a", f"{coeffs[1]}/{coeffs[0]} = {value}")]
            else:
                value = -sp.Rational(coeffs[2], coeffs[0])
                steps = [Step("By Vieta's formulas the product of the roots is -c/a", f"-{coeffs[2]}/{coeffs[0]} = {value}")]
            if value == truth:
                return None
            return _sol(steps, value, rng, noun)
        if err == "signed_difference":
            if want != "difference":
                return None
            steps.append(Step("Subtract", f"{lo} - {hi} = {lo - hi}"))
            return _sol(steps, lo - hi, rng, noun)
        combine = {"sum": f"{p} + ({q}) = {p + q}", "product": f"{p} * ({q}) = {p * q}", "difference": f"{max(p, q)} - ({min(p, q)}) = {abs(p - q)}"}
        value = {"sum": p + q, "product": p * q, "difference": abs(p - q), "largest": max(p, q)}[want]
        if want in combine:
            steps.append(Step({"sum": "Add the solutions", "product": "Multiply the solutions", "difference": "Subtract the smaller from the larger"}[want], combine[want]))
        if err == "root_sign" and value == truth:
            return None
        if err == "final_transcription":
            value = truth + rng.choice([-2, -1, 1, 2])
        return _sol(steps, value, rng, noun)

    names = [("root_sign", 3), ("one_root", 3), ("vieta_sign", 3), ("signed_difference", 3), ("divide_by_x", 3),
             ("final_transcription", 2), ("invalid_step_correct_final", 1)]
    return _instance("solution_goal", key, question, latex, build, names)


def expression_goal(rng: random.Random) -> Instance:
    want = rng.choice(["linear", "linear", "pair"])
    if want == "linear":
        a = rng.choice([k for k in range(-6, 7) if k not in (0, 1, -1)])
        s = _nz(rng, -9, 9)
        b = _nz(rng, -15, 15)
        c = a * s + b
        d = rng.choice([k for k in range(-5, 6) if k not in (0, a)])
        e = _nz(rng, -12, 12)
        eq = f"{fmt(a * X + b)} = {c}"
        target = fmt(d * X + e)
        question = rng.choice(["If {eq}, what is the value of {t}?", "If {eq}, what is {t}?", "Given that {eq}, find {t}."]).format(eq=eq, t=target)
        latex = question.replace(eq, f"${eq}$").replace(target, f"${target}$")
        truth = d * s + e
        key = ("expression_goal", a, b, c, d, e)

        def build(err: str | None) -> Solution | None:
            x_val = s
            if err == "solve_sign":
                x_val = -s
            elif err in ("pair_sum", "pair_slip"):
                return None
            steps = [Step(f"Subtract {b} from both sides" if b > 0 else f"Add {-b} to both sides", f"{a}x = {c - b}"),
                     Step(f"Divide by {a}", f"x = {x_val}")]
            value = d * x_val + e
            if err == "answer_x":
                return _sol(steps, s, rng, "value") if s != truth else None
            shown = value + (_slip(rng) if err == "invalid_step_correct_final" else 0)
            steps.append(Step("Substitute", f"{d}({x_val}) + ({e}) = {shown}"))
            if err == "solve_sign" and value == truth:
                return None
            if err == "final_transcription":
                value = truth + rng.choice([-2, -1, 1, 2])
            return _sol(steps, value, rng, "value")

        names = [("solve_sign", 3), ("answer_x", 3), ("final_transcription", 2), ("invalid_step_correct_final", 1)]
        return _instance("expression_goal", key, question, latex, build, names)

    xv, yv = rng.sample([k for k in range(-9, 10) if k != 0], 2)
    total, diff = xv + yv, xv - yv
    op = rng.choice(["product", "sum"]) if rng.random() < 0.3 else "product"
    question = f"If x + y = {total} and x - y = {diff}, what is the {op} of x and y?"
    latex = f"If $x + y = {total}$ and $x - y = {diff}$, what is the {op} of $x$ and $y$?"
    truth = xv * yv if op == "product" else xv + yv
    key = ("expression_goal", "pair", total, diff, op)

    def build_pair(err: str | None) -> Solution | None:
        x_val, y_val = xv, yv
        if err == "pair_slip":
            y_val = yv + rng.choice([1, -1])
        elif err in ("solve_sign", "answer_x"):
            return None
        steps = [Step("Add the two equations", f"2x = {2 * xv}"), Step("Divide by 2", f"x = {xv}"),
                 Step("Substitute into x + y", f"y = {total} - ({xv}) = {y_val if err != 'invalid_step_correct_final' else y_val + 1}")]
        if err == "pair_sum":
            if op == "sum":
                return None
            steps.append(Step("Add", f"{x_val} + ({y_val}) = {x_val + y_val}"))
            return _sol(steps, x_val + y_val, rng, op)
        value = x_val * y_val if op == "product" else x_val + y_val
        steps.append(Step("Multiply" if op == "product" else "Add", f"{x_val} {'*' if op == 'product' else '+'} ({y_val}) = {value}"))
        if err == "pair_slip" and value == truth:
            return None
        if err == "final_transcription":
            value = truth + rng.choice([-2, -1, 1, 2])
        return _sol(steps, value, rng, op)

    names = [("pair_slip", 3), ("pair_sum", 3), ("final_transcription", 2), ("invalid_step_correct_final", 1)]
    return _instance("expression_goal", key, question, latex, build_pair, names)


def function_value(rng: random.Random) -> Instance:
    if rng.random() < 0.6:
        a = rng.choice([k for k in range(-4, 5) if k not in (0,)])
        b = rng.randint(-9, 9)
        c = rng.randint(-12, 12)
        k = _nz(rng, -6, 6)
        f = a * X**2 + b * X + c
        body = fmt(f)
        question = rng.choice(["If f(x) = {f}, what is f({k})?", "If f(x) = {f}, what is the value of f({k})?", "Let f(x) = {f}. Find f({k})."]).format(f=body, k=k)
        latex = question.replace(f"f(x) = {body}", f"$f(x) = {body}$").replace(f"f({k})", f"$f({k})$")
        truth = int(f.subs(X, k))
        key = ("function_value", "quad", a, b, c, k)

        def build(err: str | None) -> Solution | None:
            sq = k * k
            if err == "negative_square":
                if k > 0:
                    return None
                sq = -k * k
            elif err == "coefficient_squared":
                if a in (1, -1):
                    return None
                sq = a * k * k  # (ak)^2 / a, so that a * sq = (ak)^2
            elif err in ("order_swapped", "product_instead"):
                return None
            value = a * sq + b * k + c
            shown = value + (_slip(rng) if err == "invalid_step_correct_final" else 0)
            steps = [Step(f"Substitute x = {k}", f"f({k}) = {a}({k})^2 + ({b})({k}) + ({c})"),
                     Step("Evaluate", f"{a}({sq}) + ({b * k}) + ({c}) = {shown}")]
            if err == "final_transcription":
                value = truth + rng.choice([-2, -1, 1, 2])
            if err in ("negative_square", "coefficient_squared") and value == truth:
                return None
            return _sol(steps, value, rng, "value")

        names = [("negative_square", 3), ("coefficient_squared", 3), ("final_transcription", 2), ("invalid_step_correct_final", 1)]
        return _instance("function_value", key, question, latex, build, names)

    a, b, c, d = (_nz(rng, -5, 5) for _ in range(4))
    k = _nz(rng, -6, 6)
    f_body, g_body = fmt(a * X + b), fmt(c * X + d)
    question = rng.choice(["If f(x) = {f} and g(x) = {g}, what is f(g({k}))?", "Let f(x) = {f} and g(x) = {g}. Find f(g({k}))."]).format(f=f_body, g=g_body, k=k)
    latex = question.replace(f"f(x) = {f_body}", f"$f(x) = {f_body}$").replace(f"g(x) = {g_body}", f"$g(x) = {g_body}$").replace(f"f(g({k}))", f"$f(g({k}))$")
    inner = c * k + d
    truth = a * inner + b
    key = ("function_value", "comp", a, b, c, d, k)

    def build_comp(err: str | None) -> Solution | None:
        if err in ("negative_square", "coefficient_squared"):
            return None
        if err == "order_swapped":
            fk = a * k + b
            value = c * fk + d
            if value == truth:
                return None
            steps = [Step(f"Evaluate f({k})", f"f({k}) = {a}({k}) + ({b}) = {fk}"), Step(f"Evaluate g({fk})", f"g({fk}) = {c}({fk}) + ({d}) = {value}")]
            return _sol(steps, value, rng, "value")
        if err == "product_instead":
            fk = a * k + b
            value = fk * inner
            if value == truth:
                return None
            steps = [Step(f"Evaluate g({k})", f"g({k}) = {c}({k}) + ({d}) = {inner}"), Step(f"Evaluate f({k})", f"f({k}) = {a}({k}) + ({b}) = {fk}"),
                     Step("Multiply", f"{fk} * ({inner}) = {value}")]
            return _sol(steps, value, rng, "value")
        shown_inner = inner + (1 if err == "invalid_step_correct_final" else 0)
        steps = [Step(f"Evaluate g({k})", f"g({k}) = {c}({k}) + ({d}) = {shown_inner}"),
                 Step(f"Evaluate f({inner})", f"f({inner}) = {a}({inner}) + ({b}) = {truth}")]
        value = truth + (rng.choice([-2, -1, 1, 2]) if err == "final_transcription" else 0)
        return _sol(steps, value, rng, "value")

    names = [("order_swapped", 3), ("product_instead", 3), ("final_transcription", 2), ("invalid_step_correct_final", 1)]
    return _instance("function_value", key, question, latex, build_comp, names)


def extreme_value(rng: random.Random) -> Instance:
    a = rng.choice([1, 2, 3, -1, -2, -3])
    h = _nz(rng, -7, 7)
    k = rng.randint(-15, 15)
    f = sp.expand(a * (X - h) ** 2 + k)
    want = "minimum" if a > 0 else "maximum"
    body = fmt(f)
    question = rng.choice(["What is the {w} value of {f}?", "Find the {w} value of {f}.", "What is the {w} value of {f} over all real numbers x?"]).format(w=want, f=body)
    latex = question.replace(body, f"${body}$")
    key = ("extreme_value", a, h, k)

    def build(err: str | None) -> Solution | None:
        hv = -h if err == "vertex_sign" else h
        steps = [Step("Complete the square", f"{body} = {fmt(a * (X - h) ** 2)} + ({k})" if err != "invalid_step_correct_final" else f"{body} = {fmt(a * (X - h) ** 2)} + ({k + 1})"),
                 Step(f"The {want} occurs at the vertex", f"x = {hv}")]
        if err == "x_instead":
            return _sol(steps, h, rng, f"{want} value") if h != k else None
        value = int(f.subs(X, hv))
        steps.append(Step("Evaluate there", f"f({hv}) = {value}"))
        if err == "vertex_sign" and value == k:
            return None
        if err == "final_transcription":
            value = k + rng.choice([-2, -1, 1, 2])
        return _sol(steps, value, rng, f"{want} value")

    names = [("vertex_sign", 3), ("x_instead", 3), ("final_transcription", 2), ("invalid_step_correct_final", 1)]
    return _instance("extreme_value", key, question, latex, build, names)


_WORDS = ["BANANA", "ELEVEN", "LEVEL", "PEPPER", "COOKIE", "BOOK", "APPLE", "COFFEE", "TOMATO", "PAPAYA", "LETTER",
          "RADAR", "BUBBLE", "BALLOON", "SUCCESS", "COMMITTEE", "ASSESS", "PUPPY", "GOOGOL", "MAMMAL", "TATTOO", "CHEESE",
          "MISSISSIPPI", "TENNESSEE", "ALABAMA", "DEEDED", "REFERRER", "BOOKKEEPER", "CANADA", "HAWAII", "TOOTH",
          "KAYAK", "MOMMY", "DADDY", "ROTOR", "SASSY", "ABBA", "NOON", "TEETH", "GEESE", "ERROR", "LLAMA", "OTTO"]
_PEOPLE_NOUNS = ["people", "students", "friends", "children", "players", "guests"]


def counting(rng: random.Random) -> Instance:
    want = rng.choice(["letters", "row", "circle", "committee", "officers"])
    fact = math.factorial
    if want == "letters":
        word = rng.choice(_WORDS)
        counts = {c: word.count(c) for c in sorted(set(word))}
        repeats = {c: k for c, k in counts.items() if k > 1}
        truth = fact(len(word))
        for k in repeats.values():
            truth //= fact(k)
        question = rng.choice(["How many ways are there to arrange the letters of the word {w}?", "Determine the number of ways to arrange the letters of the word {w}.",
                               "In how many ways can we arrange the letters of the word {w}?"]).format(w=word)
        key = ("counting", want, word)
        noun = "number of arrangements"
        den = " * ".join(f"{k}!" for k in repeats.values())
        den_value = math.prod(fact(k) for k in repeats.values())

        def build(err: str | None) -> Solution | None:
            n = len(word)
            steps = [Step(f"There are {n} letters; " + ", ".join(f"{c} appears {k} times" for c, k in repeats.items()), f"{n}! = {fact(n)}")]
            if err == "no_division":
                return _sol(steps, fact(n), rng, noun)
            if err == "partial_division":
                if len(repeats) < 2:
                    return None
                first = next(iter(repeats.values()))
                steps.append(Step("Divide by the repeated letter", f"{fact(n)} / {first}! = {fact(n) // fact(first)}"))
                return _sol(steps, fact(n) // fact(first), rng, noun)
            if err in ("circle_as_row", "circle_halved", "order_matters", "order_ignored", "with_repetition"):
                return None
            shown = truth + (_slip(rng) if err == "invalid_step_correct_final" else 0)
            steps.append(Step("Divide by the arrangements of each repeated letter", f"{fact(n)} / ({den}) = {fact(n)} / {den_value} = {shown}"))
            value = truth + (rng.choice([-2, -1, 1, 2]) * max(1, truth // 10) if err == "final_transcription" else 0)
            return _sol(steps, value, rng, noun)

    elif want in ("row", "circle"):
        n = rng.randint(3, 9)
        noun_word = rng.choice(_PEOPLE_NOUNS)
        if want == "row":
            question = rng.choice(["In how many ways can {n} {p} line up in a row?", "In how many ways can {n} {p} be seated in a row?",
                                   "How many ways are there for {n} {p} to sit in a row?"]).format(n=n, p=noun_word)
            truth = fact(n)
        else:
            question = rng.choice([
                "In how many ways can {n} {p} sit around a round table? Two seatings are considered equivalent if one can be rotated to form the other.",
                "In how many ways can {n} {p} be seated around a circular table if rotations are considered the same?",
            ]).format(n=n, p=noun_word)
            truth = fact(n - 1)
        key = ("counting", want, n)
        noun = "number of ways"

        def build(err: str | None) -> Solution | None:
            if want == "row":
                if err not in (None, "final_transcription", "invalid_step_correct_final", "off_by_one"):
                    return None
                m = n - 1 if err == "off_by_one" else n
                product = " * ".join(str(k) for k in range(m, 0, -1))
                shown = fact(m) + (_slip(rng) if err == "invalid_step_correct_final" else 0)
                steps = [Step("Each position is filled by one of the remaining people", f"{m}! = {product} = {shown}")]
                value = fact(m) + (rng.choice([-2, -1, 1, 2]) * max(1, fact(m) // 10) if err == "final_transcription" else 0)
                return _sol(steps, value, rng, noun)
            if err == "circle_as_row":
                return _sol([Step("Arrange everyone", f"{n}! = {fact(n)}")], fact(n), rng, noun)
            if err == "circle_halved":
                if n < 3:
                    return None
                steps = [Step("Fix one person to remove rotations", f"({n} - 1)! = {fact(n - 1)}"), Step("Divide by 2 for reflections", f"{fact(n - 1)} / 2 = {fact(n - 1) // 2}")]
                return _sol(steps, fact(n - 1) // 2, rng, noun)
            if err not in (None, "final_transcription", "invalid_step_correct_final"):
                return None
            shown = fact(n - 1) + (_slip(rng) if err == "invalid_step_correct_final" else 0)
            steps = [Step("Fix one person's seat to remove rotations; arrange the rest", f"({n} - 1)! = {n - 1}! = {shown}")]
            value = truth + (rng.choice([-2, -1, 1, 2]) * max(1, truth // 10) if err == "final_transcription" else 0)
            return _sol(steps, value, rng, noun)

    elif want == "committee":
        n = rng.randint(5, 15)
        k = rng.randint(2, min(5, n - 2))
        question = rng.choice(["In how many ways can a committee of {k} be chosen from {n} people?", "In how many ways can I select {k} students from a class of {n} students?",
                               "How many ways are there to choose {k} people from {n} people?"]).format(k=k, n=n)
        truth = math.comb(n, k)
        key = ("counting", want, n, k)
        noun = "number of ways"

        def build(err: str | None) -> Solution | None:
            if err == "order_matters":
                return _sol([Step("Choose them one at a time", f"{' * '.join(str(n - i) for i in range(k))} = {math.perm(n, k)}")], math.perm(n, k), rng, noun)
            if err == "divide_wrong_factorial":
                value = math.perm(n, k) // fact(n - k) if math.perm(n, k) % fact(n - k) == 0 else None
                if value is None or value == truth:
                    return None
                steps = [Step("Choose in order", f"{' * '.join(str(n - i) for i in range(k))} = {math.perm(n, k)}"),
                         Step(f"Divide by ({n} - {k})!", f"{math.perm(n, k)} / {fact(n - k)} = {value}")]
                return _sol(steps, value, rng, noun)
            if err not in (None, "final_transcription", "invalid_step_correct_final"):
                return None
            shown = math.perm(n, k) + (_slip(rng) if err == "invalid_step_correct_final" else 0)
            steps = [Step("Choose in order", f"{' * '.join(str(n - i) for i in range(k))} = {shown}"),
                     Step(f"Order does not matter: divide by {k}!", f"{math.perm(n, k)} / {fact(k)} = {truth}")]
            value = truth + (rng.choice([-2, -1, 1, 2]) * max(1, truth // 10) if err == "final_transcription" else 0)
            return _sol(steps, value, rng, noun)

    else:
        roles = rng.choice([["president", "vice-president"], ["president", "secretary", "treasurer"], ["president", "vice-president", "treasurer"],
                            ["captain", "vice-captain"]])
        n = rng.randint(4, 20)
        role_text = (" and ".join(f"a {r}" for r in roles) if len(roles) == 2
                     else ", ".join(f"a {r}" for r in roles[:-1]) + f" and a {roles[-1]}")
        question = rng.choice([
            "In how many ways can {r} be chosen from a group of {n} people if no one can hold more than one office?",
            "How many ways can we choose {r} from {n} members if no member can hold more than one office?",
        ]).format(r=role_text, n=n)
        k = len(roles)
        truth = math.perm(n, k)
        key = ("counting", want, n, tuple(roles))
        noun = "number of ways"

        def build(err: str | None) -> Solution | None:
            if err == "order_ignored":
                return _sol([Step(f"Choose {k} of the {n}", f"{n}! / ({k}! * {n - k}!) = {math.comb(n, k)}")], math.comb(n, k), rng, noun)
            if err == "with_repetition":
                return _sol([Step("Each office can go to anyone", f"{n}^{k} = {n**k}")], n**k, rng, noun)
            if err not in (None, "final_transcription", "invalid_step_correct_final"):
                return None
            shown = truth + (_slip(rng) if err == "invalid_step_correct_final" else 0)
            steps = [Step("Fill the offices one at a time with different people", f"{' * '.join(str(n - i) for i in range(k))} = {shown}")]
            if err == "invalid_step_correct_final":
                steps.append(Step("So the count is", str(truth)))
            value = truth + (rng.choice([-2, -1, 1, 2]) * max(1, truth // 10) if err == "final_transcription" else 0)
            return _sol(steps, value, rng, noun)

    names = [("no_division", 3), ("partial_division", 3), ("off_by_one", 3), ("circle_as_row", 3), ("circle_halved", 3),
             ("order_matters", 3), ("divide_wrong_factorial", 3), ("order_ignored", 3), ("with_repetition", 3),
             ("final_transcription", 2), ("invalid_step_correct_final", 1)]
    return _instance("counting", key, question, question, build, names, level="Algebra II")


FAMILIES = {
    "gcd_lcm": gcd_lcm,
    "remainder": remainder,
    "divisors": divisors,
    "solution_goal": solution_goal,
    "expression_goal": expression_goal,
    "function_value": function_value,
    "extreme_value": extreme_value,
    "counting": counting,
}


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------


def _examples(inst: Instance, rng: random.Random, problem_id: str) -> list[dict]:
    out = []
    for i in range(2):
        style = rng.choice(ID_STYLES)
        q = inst.latex_question if style == "latex" and rng.random() < 0.7 else inst.question
        out.append(dict(question=q, model_answer=render(inst.correct, style, rng), label_hallucinated=0,
                        error_type="none", severity=0, style=style, variant=f"c{i}"))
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
        q = inst.latex_question if style == "latex" and rng.random() < 0.7 else inst.question
        out.append(dict(question=q, model_answer=render(sol, style, rng), label_hallucinated=1,
                        error_type=name, severity=inst.severity[name], style=style, variant=f"e{made}"))
        made += 1
    for ex in out:
        ex.update(family=inst.family, student_level=inst.level, problem_id=problem_id)
    return out


def generate(seed: int = 2028, n_dev: int = 40, n_test: int = 60) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    seen: set = set()
    splits: dict[str, list[dict]] = {"value_dev": [], "value_test": []}
    for family, make in FAMILIES.items():
        made, attempts = 0, 0
        while made < n_dev + n_test and attempts < 50 * (n_dev + n_test):
            attempts += 1
            inst = make(rng)
            if inst.key in seen:
                continue
            seen.add(inst.key)
            split = "value_dev" if made < n_dev else "value_test"
            splits[split].extend(_examples(inst, rng, f"{family}-{made:04d}"))
            made += 1
    for split, rows in splits.items():
        for i, row in enumerate(rows):
            row["id"] = f"{split}-{i:05d}"
            row["split"] = split
    return splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=2028)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    splits = generate(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    fields = ["id", "split", "problem_id", "family", "style", "student_level", "question", "model_answer", "label_hallucinated", "error_type", "severity", "variant"]
    manifest = {"seed": args.seed, "splits": {}}
    for split, rows in splits.items():
        path = args.out / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps({k: row[k] for k in fields}, ensure_ascii=False) + "\n")
        manifest["splits"][split] = {
            "n": len(rows),
            "sha256_16": hashlib.sha256(path.read_bytes()).hexdigest()[:16],
            "label_counts": dict(Counter(r["label_hallucinated"] for r in rows)),
            "families": dict(Counter(r["family"] for r in rows)),
            "error_types": dict(Counter(r["error_type"] for r in rows)),
        }
        print(f"{split:10s} n={len(rows):4d} labels={manifest['splits'][split]['label_counts']}")
    dev_q = {r["question"] for r in splits["value_dev"]}
    manifest["question_overlap"] = len(dev_q & {r["question"] for r in splits["value_test"]})
    print("question overlap dev/test:", manifest["question_overlap"])
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
