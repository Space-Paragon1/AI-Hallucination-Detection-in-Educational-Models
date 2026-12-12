"""Proofs of identities (v1.7 family set): a separate evaluation set for ``backend/app/verifiers/identity.py``.

HG-Bench and the other sets are not changed. Three families of true identities, each proved as a chain
of rewrites from one side to the other:

- ``id_poly``: (x + p)^2 - (x - p)^2 = 4px, (x + p)(x - p) + p^2 = x^2, (x + p)^3, x^3 - p^3 factored,
  and (a + kb)^2 - (a - kb)^2 = 4kab;
- ``id_rational``: (x^2 - p^2)/(x - p) = x + p, 1/(x - p) - 1/(x + p) = 2p/(x^2 - p^2) and a quadratic
  over one of its factors;
- ``id_trig``: sin^2 u/(1 - cos u) = 1 + cos u, (sin u + cos u)^2 = 1 + sin 2u, cos^4 u - sin^4 u = cos 2u,
  sin 2u/(1 + cos 2u) = tan u, with u = x, 2x, 3x, t or θ.

Errors are the slips tutors make in such proofs: a power of a sum taken term by term, a sign lost in an
expansion, a Pythagorean identity misremembered (sin^2 u = 1 + cos^2 u), sin 2u written 2 sin u, terms
cancelled across a sum. A slip is either *fudged* (the chain still ends at the right side, severity 1)
or followed through to the claim that the statement is not an identity (severity 3). The severity-2 error
keeps every step right and concludes that the statement is false.

Run: ``python -m experiments.benchmark.identities`` (deterministic for a given --seed).
"""

from __future__ import annotations

import argparse
import itertools
import random
from pathlib import Path

import sympy as sp

from backend.app.symbolic.parser import parse_math
from experiments.benchmark.families import Instance, Solution, Step
from experiments.benchmark.mathfmt import to_latex
from experiments.benchmark.render import render
from experiments.benchmark.trig import write

OUT_DIR = Path("data/identities")
STYLES = ["arrow", "prose", "numbered", "latex"]  # a proof is never a bare final answer
COUNTS = {"id_poly": (40, 60), "id_rational": (30, 45), "id_trig": (20, 30)}


def _sg(v: int) -> str:
    return f"+ {v}" if v >= 0 else f"- {-v}"


def _term(coef: int, var: str) -> str:
    """``coef·var`` with its sign: '+ 6x', '- x'."""
    mag = "" if abs(coef) == 1 else str(abs(coef))
    return f"{'+' if coef >= 0 else '-'} {mag}{var}"


_POINTS = (0.31, 0.77, 1.29, -0.43, 2.05, -1.37)


def _holds(a: str, b: str) -> bool:
    """Numerically, at points where both sides are defined (a sanity check on the generator's own chains)."""
    ea, eb = parse_math(a), parse_math(b)
    symbols = sorted(ea.free_symbols | eb.free_symbols, key=lambda v: v.name)
    fa, fb = sp.lambdify(symbols, ea, "math"), sp.lambdify(symbols, eb, "math")
    checked = 0
    for k, point in enumerate(_POINTS):
        args = [point + 0.17 * i * (k + 1) for i in range(len(symbols))]
        try:
            va, vb = fa(*args), fb(*args)
        except (ZeroDivisionError, ValueError):
            continue
        checked += 1
        if abs(va - vb) > 1e-9 * max(1.0, abs(va), abs(vb)):
            return False
    return checked >= 3


def _poly(rng: random.Random):
    kind = rng.choice(["diff_squares", "conjugate", "cube", "factor_cubes", "two_var"])
    p = rng.randint(1, 12)
    var = rng.choice(["x", "x", "y", "t"])
    if kind == "diff_squares":
        lhs, rhs = f"(x + {p})^2 - (x - {p})^2", f"{4 * p}x"
        chain = [lhs, f"(x^2 {_term(2 * p, 'x')} + {p * p}) - (x^2 {_term(-2 * p, 'x')} + {p * p})",
                 f"x^2 {_term(2 * p, 'x')} + {p * p} - x^2 {_term(2 * p, 'x')} - {p * p}", rhs]
        slips = {
            "power_of_sum": [lhs, f"(x^2 + {p * p}) - (x^2 + {p * p})", "0"],
            "sign_slip": [lhs, f"(x^2 {_term(2 * p, 'x')} + {p * p}) - (x^2 {_term(-2 * p, 'x')} - {p * p})",
                          f"{4 * p}x + {2 * p * p}"],
        }
        descs = ["Expand both squares", "Remove the brackets", "Collect like terms"]
    elif kind == "conjugate":
        lhs, rhs = f"(x + {p})(x - {p}) + {p * p}", "x^2"
        chain = [lhs, f"x^2 - {p * p} + {p * p}", rhs]
        slips = {"sign_slip": [lhs, f"x^2 + {p * p} + {p * p}", f"x^2 + {2 * p * p}"]}
        descs = ["Expand the product", "Simplify"]
    elif kind == "cube":
        lhs, rhs = f"(x + {p})^3", f"x^3 + {3 * p}x^2 + {3 * p * p}x + {p ** 3}"
        chain = [lhs, f"(x + {p})(x^2 + {2 * p}x + {p * p})",
                 f"x^3 + {2 * p}x^2 + {p * p}x + {p}x^2 + {2 * p * p}x + {p ** 3}", rhs]
        slips = {"power_of_sum": [lhs, f"x^3 + {p ** 3}"],
                 "sign_slip": [lhs, f"(x + {p})(x^2 + {2 * p}x + {p * p})",
                               f"x^3 + {2 * p}x^2 + {p * p}x + {p}x^2 + {p * p}x + {p ** 3}",
                               f"x^3 + {3 * p}x^2 + {2 * p * p}x + {p ** 3}"]}
        descs = ["Write the cube as a square times a factor", "Expand", "Collect like terms"]
    elif kind == "factor_cubes":
        lhs, rhs = f"x^3 - {p ** 3}", f"(x - {p})(x^2 + {p}x + {p * p})"
        # Proved from the right side, as textbooks do.
        chain = [rhs, f"x^3 + {p}x^2 + {p * p}x - {p}x^2 - {p * p}x - {p ** 3}", lhs]
        slips = {"sign_slip": [rhs, f"x^3 + {p}x^2 + {p * p}x - {p}x^2 + {p * p}x - {p ** 3}",
                               f"x^3 + {2 * p * p}x - {p ** 3}"]}
        descs = ["Expand the right side", "Collect like terms"]
    else:
        k = rng.randint(1, 3)
        kb = "b" if k == 1 else f"{k}b"
        lhs, rhs = f"(a + {kb})^2 - (a - {kb})^2", f"{4 * k}ab"
        chain = [lhs, f"(a^2 + {2 * k}ab + {k * k}b^2) - (a^2 - {2 * k}ab + {k * k}b^2)", rhs]
        slips = {"power_of_sum": [lhs, f"(a^2 + {k * k}b^2) - (a^2 + {k * k}b^2)", "0"]}
        descs = ["Expand both squares", "Collect like terms"]
        p = k
    if kind == "two_var":
        var = "ab"
    else:  # the templates are written in x
        lhs, rhs, chain = (lhs.replace("x", var), rhs.replace("x", var), [c.replace("x", var) for c in chain])
        slips = {k: [c.replace("x", var) for c in v] for k, v in slips.items()}
    return ("poly", kind, p, var), lhs, rhs, chain, slips, descs


def _rational(rng: random.Random):
    kind = rng.choice(["quotient", "fractions", "quadratic"])
    p = rng.randint(1, 9)
    if kind == "quotient":
        lhs, rhs = f"(x^2 - {p * p})/(x - {p})", f"x + {p}"
        chain = [lhs, f"(x - {p})(x + {p})/(x - {p})", rhs]
        slips = {"cancel_terms": [lhs, f"x^2/x - {p * p}/{p}", f"x - {p}"]}
        descs = ["Factor the numerator", "Cancel the common factor"]
    elif kind == "fractions":
        lhs, rhs = f"1/(x - {p}) - 1/(x + {p})", f"{2 * p}/(x^2 - {p * p})"
        chain = [lhs, f"((x + {p}) - (x - {p}))/((x - {p})(x + {p}))", rhs]
        slips = {"sign_slip": [lhs, f"((x + {p}) - (x - {p}))/((x - {p})(x + {p}))", f"{2 * p}/(x^2 + {p * p})"],
                 "cancel_terms": [lhs, f"1/((x - {p}) - (x + {p}))", f"-1/{2 * p}"]}
        descs = ["Use a common denominator", "Simplify"]
    else:
        q = rng.choice([v for v in range(-6, 8) if v not in (0, p, -p)])
        b, c = p + q, p * q
        lhs, rhs = f"(x^2 {_term(b, 'x')} {_sg(c)})/(x + {p})", f"x {_sg(q)}"
        chain = [lhs, f"(x + {p})(x {_sg(q)})/(x + {p})", rhs]
        slips = {"sign_slip": [lhs, f"(x + {p})(x {_sg(-q)})/(x + {p})", f"x {_sg(-q)}"]}
        descs = ["Factor the numerator", "Cancel the common factor"]
        p = (p, q)
    return ("rational", kind, p), lhs, rhs, chain, slips, descs


def _trig(rng: random.Random):
    kind = rng.choice(["pythag_quotient", "square_sum", "fourth_powers", "half_angle_tan"])
    var = rng.choice(["x", "x", "t", "θ", "y"])
    k = rng.choice([1, 1, 2, 3, 4])
    u = var if k == 1 else f"{k}{var}"
    s, c = (f"sin {u}", f"cos {u}") if k == 1 else (f"sin({u})", f"cos({u})")
    s2, c2 = (f"sin^2 {u}", f"cos^2 {u}") if k == 1 else (f"sin^2({u})", f"cos^2({u})")
    du = f"{2 * k}{var}"
    if kind == "pythag_quotient":
        lhs, rhs = f"{s2}/(1 - {c})", f"1 + {c}"
        chain = [lhs, f"(1 - {c2})/(1 - {c})", f"(1 - {c})(1 + {c})/(1 - {c})", rhs]
        slips = {"wrong_identity": [lhs, f"(1 + {c2})/(1 - {c})", rhs]}
        descs = [f"Use {s2} = 1 - {c2}", "Factor the difference of squares", "Cancel the common factor"]
    elif kind == "square_sum":
        lhs, rhs = f"({s} + {c})^2", f"1 + sin({du})"
        chain = [lhs, f"{s2} + 2 {s} {c} + {c2}", f"1 + 2 {s} {c}", rhs]
        slips = {"power_of_sum": [lhs, f"{s2} + {c2}", "1"],
                 "double_angle": [lhs, f"{s2} + 2 {s} {c} + {c2}", f"1 + 2 {s} {c}", f"1 + 2 {s}"]}
        descs = ["Expand the square", f"Use {s2} + {c2} = 1", "Use the double-angle formula"]
    elif kind == "fourth_powers":
        lhs, rhs = f"cos^4({u}) - sin^4({u})", f"cos({du})"
        chain = [lhs, f"({c2} - {s2})({c2} + {s2})", f"{c2} - {s2}", rhs]
        slips = {"wrong_identity": [lhs, f"({c2} - {s2})({c2} + {s2})", f"{c2} - {s2}", f"1 - 2 {c2}"]}
        descs = ["Factor the difference of squares", f"Use {c2} + {s2} = 1", "Use the double-angle formula"]
    else:
        lhs, rhs = f"sin({du})/(1 + cos({du}))", f"tan({u})"
        chain = [lhs, f"2 {s} {c}/(1 + 2 {c2} - 1)", f"2 {s} {c}/(2 {c2})", f"{s}/{c}", rhs]
        slips = {"double_angle": [lhs, f"2 {s}/(1 + 2 {c2} - 1)", f"{s}/{c2}"]}
        descs = ["Use the double-angle formulas", "Simplify the denominator", "Cancel 2 cos u", "Write as a tangent"]
    return ("trig", kind, var, k), lhs, rhs, chain, slips, descs


MAKERS = {"id_poly": _poly, "id_rational": _rational, "id_trig": _trig}
_QUESTIONS = [
    ("Prove that {i}.", "Prove that ${i}$."),
    ("Show that {i}.", "Show that ${i}$."),
    ("Verify the identity {i}.", "Verify the identity ${i}$."),
    ("Prove the identity: {i}", "Prove the identity: ${i}$"),
]


def _proof_steps(chain: list[str], descs: list[str], rng: random.Random, sides: bool) -> list[Step]:
    steps = []
    for i in range(1, len(chain)):
        left = chain[i - 1]
        if i == 1 and sides:
            left = f"LHS = {left}"
        desc = descs[i - 1] if i - 1 < len(descs) else "Simplify"
        steps.append(Step(desc, f"{left} = {chain[i]}"))
    return steps


def _build(family: str, rng: random.Random, seen: set) -> Instance | None:
    key, lhs, rhs, chain, slips, descs = MAKERS[family](rng)
    if key in seen:
        return None
    assert all(_holds(a, b) for a, b in itertools.pairwise(chain)), (lhs, rhs)
    identity = f"{lhs} = {rhs}"
    q_plain, q_tex = rng.choice(_QUESTIONS)
    question = q_plain.format(i=identity)
    latex_question = q_tex.format(i=to_latex(identity).replace("θ", "\\theta "))
    from_lhs = chain[0] == lhs
    sides = from_lhs and rng.random() < 0.4
    correct = Solution(_proof_steps(chain, descs, rng, sides), "LHS = RHS" if from_lhs else "RHS = LHS", "\\text{LHS} = \\text{RHS}")
    errors, severity = {}, {}
    for name, bad in slips.items():
        if all(_holds(a, b) for a, b in itertools.pairwise(bad)):
            raise AssertionError(f"slip {name} has no false link: {bad}")
        target = chain[-1]

        def fudged(bad=bad, target=target):
            # The slip, then a jump to the side to be proved, as if it followed.
            path = bad if bad[-1] == target else [*bad, target]
            return Solution(_proof_steps(path, descs, rng, sides), "LHS = RHS" if from_lhs else "RHS = LHS",
                            "\\text{LHS} = \\text{RHS}")

        def followed(bad=bad, target=target):
            if bad[-1] == target or _holds(bad[-1], target):
                return None
            steps = _proof_steps(bad, descs, rng, sides)
            steps.append(Step("Compare", f"{bad[-1]} is not {target}"))
            return Solution(steps, "the statement is not an identity", "\\text{not an identity}")

        errors[f"{name}_fudged"], severity[f"{name}_fudged"] = fudged, 1
        errors[f"{name}_false_claim"], severity[f"{name}_false_claim"] = followed, 3

    def wrong_conclusion():
        return Solution(_proof_steps(chain, descs, rng, sides), "the statement is not an identity", "\\text{not an identity}")

    errors["wrong_conclusion"], severity["wrong_conclusion"] = wrong_conclusion, 2
    return Instance(family, key, question, latex_question, "Algebra II" if family != "id_trig" else "Precalculus",
                    correct, errors, severity)


def _latex(text: str) -> str:
    return text.replace("θ", "\\theta ")


def _examples(inst: Instance, rng: random.Random, problem_id: str) -> list[dict]:
    out = []
    for i in range(2):
        style = rng.choice(STYLES)
        q = inst.latex_question if style == "latex" and rng.random() < 0.7 else inst.question
        text = render(inst.correct, style, rng)
        out.append(dict(question=q, model_answer=_latex(text) if style == "latex" else text, label_hallucinated=0,
                        error_type="none", severity=0, style=style, variant=f"c{i}"))
    names = list(inst.errors)
    rng.shuffle(names)
    made = 0
    for name in names:
        if made == 2:
            break
        sol = inst.errors[name]()
        if sol is None:
            continue
        style = rng.choice(STYLES)
        q = inst.latex_question if style == "latex" and rng.random() < 0.7 else inst.question
        text = render(sol, style, rng)
        out.append(dict(question=q, model_answer=_latex(text) if style == "latex" else text, label_hallucinated=1,
                        error_type=name, severity=inst.severity[name], style=style, variant=f"e{made}"))
        made += 1
    for ex in out:
        ex.update(family=inst.family, student_level=inst.level, problem_id=problem_id)
    return out


def generate(seed: int = 2032, prefix: str = "identity") -> dict[str, list[dict]]:
    rng = random.Random(seed)
    seen: set = set()
    splits: dict[str, list[dict]] = {f"{prefix}_dev": [], f"{prefix}_test": []}
    for family in MAKERS:
        n_dev, n_test = COUNTS[family]
        made, attempts = 0, 0
        while made < n_dev + n_test and attempts < 200 * (n_dev + n_test):
            attempts += 1
            inst = _build(family, rng, seen)
            if inst is None:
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
    parser.add_argument("--seed", type=int, default=2032)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    write(generate(args.seed), args.out, args.seed)


if __name__ == "__main__":
    main()
