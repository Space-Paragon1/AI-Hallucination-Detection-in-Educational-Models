"""Inequality problems for HG-Bench (a separate, later family set; the v1.0 splits are not changed).

Four problem types, each with the errors students and tutor models make on them:

- ``linear``: ``ax + b < c``, ``a(x + b) >= c``, ``ax + b <= cx + d``. Errors: not reversing the sign when
  dividing by a negative, reversing it when dividing by a positive, sign errors when moving terms,
  arithmetic slips, a strict/non-strict endpoint mix-up.
- ``compound``: ``c1 < ax + b <= c2``. Errors: keeping only one bound, not reversing both signs, slips.
- ``absolute``: ``|x - h| < r`` and ``|x - h| > r``. Errors: solving only one case, the wrong connective
  ("between" instead of "outside" and back).
- ``quadratic``: ``(x - r1)(x - r2)`` expanded, compared with 0. Errors: the wrong region (inside vs
  outside the roots), factoring errors, endpoint mix-ups.

Every type also has the severity-1 error (an invalid step, right final answer) and the severity-2 error
(right work, wrong final statement). Errors propagate through later steps, as in the v1.0 families.

Run: ``python -m experiments.benchmark.inequalities`` (deterministic for a given --seed).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import sympy as sp

from experiments.benchmark.families import Instance, Solution, Step, _nz, _slip
from experiments.benchmark.mathfmt import fmt, lhs_linear
from experiments.benchmark.render import ID_STYLES, render

OUT_DIR = Path("data/inequalities")
VARS = ["x", "x", "x", "x", "y", "n", "t"]
FLIP = {"<": ">", ">": "<", "<=": ">=", ">=": "<="}
STRICT_SWAP = {"<": "<=", "<=": "<", ">": ">=", ">=": ">"}


def _num(v) -> str:
    v = sp.nsimplify(v)
    return str(int(v)) if v.is_Integer else sp.sstr(v)


class _Fmt:
    """How one answer writes relations: '<=' or '≤', and relations or interval notation for the result."""

    def __init__(self, rng: random.Random):
        self.unicode = rng.random() < 0.5
        self.intervals = rng.random() < 0.3

    def op(self, op: str) -> str:
        return {"<=": "≤", ">=": "≥"}.get(op, op) if self.unicode else op

    def rel(self, left: str, op: str, right: str) -> str:
        return f"{left} {self.op(op)} {right}"

    def ray(self, v: str, op: str, c) -> str:
        """The set {v op c} as the final statement."""
        if not self.intervals:
            return self.rel(v, op, _num(c))
        c = _num(c)
        return {"<": f"(-∞, {c})", "<=": f"(-∞, {c}]", ">": f"({c}, ∞)", ">=": f"[{c}, ∞)"}[op]

    def between(self, v: str, lo, lo_op: str, hi, hi_op: str) -> str:
        if not self.intervals:
            return f"{_num(lo)} {self.op(lo_op)} {v} {self.op(hi_op)} {_num(hi)}"
        return f"{'(' if lo_op == '<' else '['}{_num(lo)}, {_num(hi)}{')' if hi_op == '<' else ']'}"

    def outside(self, v: str, lo, lo_op: str, hi, hi_op: str) -> str:
        """v lo_op lo or v hi_op hi, with lo_op in (<, <=) and hi_op in (>, >=)."""
        if not self.intervals:
            return f"{self.rel(v, lo_op, _num(lo))} or {self.rel(v, hi_op, _num(hi))}"
        return f"{self.ray(v, lo_op, lo)} ∪ {self.ray(v, hi_op, hi)}"


def _question(rng: random.Random, v: str, ineq: str, latex_ineq: str) -> tuple[str, str]:
    phrasing = rng.choice(["Solve {i}.", "Solve for {v}: {i}", "Solve the inequality {i}.", "Find all real {v} such that {i}."])
    return phrasing.format(v=v, i=ineq), phrasing.format(v=v, i=f"${latex_ineq}$")


def _latex(s: str) -> str:
    return s.replace("<=", "\\le ").replace(">=", "\\ge ").replace("≤", "\\le ").replace("≥", "\\ge ")


def _instance(family, key, v, ineq, rng, build, names) -> Instance:
    question, latex_question = _question(rng, v, ineq, _latex(ineq))
    errors: dict[str, Callable[[], Solution | None]] = {n: (lambda n=n: build(n)) for n, _ in names}
    return Instance(family, key, question, latex_question, rng.choice(["Algebra I", "Algebra II"]), build(None), errors, dict(names))


# ---------------------------------------------------------------------------
# Families
# ---------------------------------------------------------------------------


def linear(rng: random.Random) -> Instance:
    v = rng.choice(VARS)
    op = rng.choice(list(FLIP))
    s = _nz(rng, -9, 9)
    form = rng.choice(["ax+b", "ax+b", "a(x+b)", "ax+b|cx+d"])
    a = rng.choice([k for k in range(-7, 8) if k not in (0, 1, -1)])
    b = _nz(rng, -15, 15)
    if form == "ax+b":
        rhs = a * s + b
        ineq = f"{lhs_linear(a, v, b)} {op} {rhs}"
        first = (f"Subtract {b} from both sides" if b > 0 else f"Add {-b} to both sides", a, rhs - b)
        lead: list[tuple[str, str]] = []
    elif form == "a(x+b)":
        rhs = a * (s + b)
        ineq = f"{a}({lhs_linear(1, v, b)}) {op} {rhs}"
        lead = [("Distribute", f"{lhs_linear(a, v, a * b)} {{op}} {rhs}")]
        first = (f"Subtract {a * b} from both sides" if a * b > 0 else f"Add {-a * b} to both sides", a, rhs - a * b)
    else:
        # ax + b op cx + d  ->  (a - c)x + b op d  ->  (a - c)x op d - b, with |a - c| >= 2.
        c = rng.choice([k for k in range(-6, 7) if k != 0 and abs(a - k) > 1])
        a_eff = a - c
        d = a_eff * s + b
        ineq = f"{lhs_linear(a, v, b)} {op} {lhs_linear(c, v, d)}"
        lead = [(f"Subtract {c}{v} from both sides" if c > 0 else f"Add {-c}{v} to both sides", f"{lhs_linear(a_eff, v, b)} {{op}} {d}")]
        first = (f"Subtract {b} from both sides" if b > 0 else f"Add {-b} to both sides", a_eff, d - b)
        a = a_eff
    move, coef, moved = first
    key = ("linear", form, a, b, s, op, v)

    def build(err: str | None) -> Solution | None:
        f = _Fmt(rng)
        steps = [Step(desc, math.format(op=f.op(op))) for desc, math in lead]
        value = moved
        if err == "sign_error":
            value = moved + 2 * (b if form != "a(x+b)" else coef * b)
            if value == moved:
                return None
        elif err == "arithmetic_slip":
            value = moved + _slip(rng)
        shown = value + (_slip(rng) if err == "invalid_step_correct_final" and coef > 0 else 0)
        steps.append(Step(move, f.rel(f"{coef}{v}", op, str(shown))))
        boundary = sp.Rational(value, coef)
        out_op = FLIP[op] if coef < 0 else op
        if err == "no_flip":
            if coef > 0:
                return None
            out_op = op
        elif err == "flip_positive":
            if coef < 0:
                return None
            out_op = FLIP[op]
        flip_note = " and reverse the inequality sign" if (coef < 0 and err != "no_flip") or err == "flip_positive" else ""
        step_op = op if err == "invalid_step_correct_final" and coef < 0 else out_op
        steps.append(Step(f"Divide both sides by {coef}{flip_note}", f.rel(v, step_op, _num(boundary))))
        if err == "invalid_step_correct_final" and coef < 0:
            steps.append(Step("Dividing by a negative number reverses the sign", f.rel(v, out_op, _num(boundary))))
        final_op, final_b = out_op, boundary
        if err == "endpoint_error":
            final_op = STRICT_SWAP[out_op]
        elif err == "final_transcription":
            final_b = boundary + rng.choice([1, -1])
        final = f.ray(v, final_op, final_b)
        return Solution(steps, final, final)

    names = [("no_flip", 3), ("flip_positive", 3), ("sign_error", 3), ("arithmetic_slip", 3), ("endpoint_error", 2),
             ("final_transcription", 2), ("invalid_step_correct_final", 1)]
    return _instance("linear_inequality", key, v, ineq, rng, build, names)


def compound(rng: random.Random) -> Instance:
    v = rng.choice(VARS)
    lo, hi = sorted(rng.sample(range(-9, 10), 2))
    a = rng.choice([2, 3, 4, 5, -2, -3]) if rng.random() < 0.3 else rng.choice([2, 3, 4, 5])
    b = _nz(rng, -9, 9)
    op1, op2 = rng.choice(["<", "<="]), rng.choice(["<", "<="])
    # Solution lo (op_lo) v (op_hi) hi. For a < 0 the outer bounds swap when dividing.
    if a > 0:
        c1, c2, op_lo, op_hi = a * lo + b, a * hi + b, op1, op2
    else:
        c1, c2, op_lo, op_hi = a * hi + b, a * lo + b, op2, op1
    ineq = f"{c1} {op1} {lhs_linear(a, v, b)} {op2} {c2}"
    key = ("compound", a, b, lo, hi, op1, op2, v)

    def build(err: str | None) -> Solution | None:
        f = _Fmt(rng)
        m1, m2 = c1 - b, c2 - b
        if err == "arithmetic_slip":
            m1 += _slip(rng)
        steps = [Step(f"Subtract {b} from all three parts" if b > 0 else f"Add {-b} to all three parts",
                      f"{m1} {f.op(op1)} {a}{v} {f.op(op2)} {m2 + (_slip(rng) if err == 'invalid_step_correct_final' else 0)}")]
        b1, b2 = sp.Rational(m1, a), sp.Rational(m2, a)
        if a > 0:
            steps.append(Step(f"Divide all three parts by {a}", f"{_num(b1)} {f.op(op1)} {v} {f.op(op2)} {_num(b2)}"))
            new_lo, new_hi = b1, b2
        elif err == "no_flip":
            steps.append(Step(f"Divide all three parts by {a}", f"{_num(b1)} {f.op(op1)} {v} {f.op(op2)} {_num(b2)}"))
            final = f"{_num(b1)} {f.op(op1)} {v} {f.op(op2)} {_num(b2)}"
            return Solution(steps, final, final)
        else:
            steps.append(Step(f"Divide all three parts by {a} and reverse both signs",
                              f"{_num(b1)} {f.op(FLIP[op1])} {v} {f.op(FLIP[op2])} {_num(b2)}"))
            new_lo, new_hi = b2, b1
        if err == "no_flip":
            return None
        lo_op, hi_op = op_lo, op_hi
        if err == "endpoint_error":
            lo_op = STRICT_SWAP[lo_op]
        if err == "one_side_only":
            final = f.ray(v, hi_op, new_hi)
        elif err == "final_transcription":
            final = f.between(v, new_lo, lo_op, new_hi + rng.choice([1, 2]), hi_op)
        else:
            final = f.between(v, new_lo, lo_op, new_hi, hi_op)
        return Solution(steps, final, final)

    names = [("one_side_only", 3), ("no_flip", 3), ("arithmetic_slip", 3), ("endpoint_error", 2), ("final_transcription", 2),
             ("invalid_step_correct_final", 1)]
    return _instance("compound_inequality", key, v, ineq, rng, build, names)


def absolute(rng: random.Random) -> Instance:
    v = rng.choice(VARS)
    h, r = _nz(rng, -8, 8), rng.randint(1, 9)
    op = rng.choice(list(FLIP))
    inner = lhs_linear(1, v, -h)
    ineq = f"|{inner}| {op} {r}"
    key = ("absolute", h, r, op, v)
    less = op in ("<", "<=")

    def build(err: str | None) -> Solution | None:
        f = _Fmt(rng)
        steps = []
        lo, hi = h - r, h + r
        if err == "arithmetic_slip":
            hi += _slip(rng)
        between_step = f"{-r} {f.op(op if less else FLIP[op])} {inner} {f.op(op if less else FLIP[op])} {r}"
        cases_step = f"{f.rel(inner, op, str(r))} or {f.rel(inner, FLIP[op], str(-r))}"
        if less:
            shown = cases_step if err == "invalid_step_correct_final" else between_step
            steps.append(Step("Rewrite as a compound inequality", shown))
            steps.append(Step(f"Add {h} to all three parts" if h > 0 else f"Subtract {-h} from all three parts",
                              f"{lo} {f.op(op)} {v} {f.op(op)} {hi}"))
        else:
            shown = between_step if err == "invalid_step_correct_final" else cases_step
            steps.append(Step("Split into two cases", shown))
            steps.append(Step(f"Add {h} to both sides of each" if h > 0 else f"Subtract {-h} from both sides of each",
                              f"{f.rel(v, op, str(hi))} or {f.rel(v, FLIP[op], str(lo))}"))
        lo_op = "<" if op in ("<", ">") else "<="
        if err == "endpoint_error":
            lo_op = STRICT_SWAP[lo_op]
        hi_op_between, hi_op_out = lo_op, FLIP[lo_op]
        if err == "one_case":
            final = f.ray(v, op, hi)
        elif less != (err == "wrong_connective"):
            final = f.between(v, lo, lo_op, hi, hi_op_between)
        else:
            final = f.outside(v, lo, lo_op, hi, hi_op_out)
        if err == "final_transcription":
            final = final.replace(_num(lo), _num(lo - 1), 1) if lo != hi else None
            if final is None:
                return None
        if err == "wrong_connective":
            steps = steps[:1]
        return Solution(steps, final, final)

    names = [("one_case", 3), ("wrong_connective", 3), ("arithmetic_slip", 3), ("endpoint_error", 2), ("final_transcription", 2),
             ("invalid_step_correct_final", 1)]
    return _instance("absolute_inequality", key, v, ineq, rng, build, names)


def quadratic(rng: random.Random) -> Instance:
    v = rng.choice(VARS)
    V = sp.Symbol(v)
    r1, r2 = sorted(rng.sample([k for k in range(-9, 10)], 2))
    op = rng.choice(list(FLIP))
    poly = sp.expand((V - r1) * (V - r2))
    ineq = f"{fmt(poly.subs(V, sp.Symbol('x'))).replace('x', v)} {op} 0"
    key = ("quadratic", r1, r2, op, v)
    inside = op in ("<", "<=")

    def factored(p1, p2) -> str:
        return f"({lhs_linear(1, v, -p1)})({lhs_linear(1, v, -p2)})"

    def build(err: str | None) -> Solution | None:
        f = _Fmt(rng)
        p1, p2 = r1, r2
        if err == "factoring_error":
            p1, p2 = -r2, -r1
            if {p1, p2} == {r1, r2}:
                return None
        shown = (-r1, -r2) if err == "invalid_step_correct_final" else (p1, p2)
        if err == "invalid_step_correct_final" and {-r1, -r2} == {r1, r2}:
            return None
        steps = [Step("Factor", f"{factored(*shown)} {f.op(op)} 0"),
                 Step("Find the boundary points", f"{v} = {_num(min(p1, p2))} and {v} = {_num(max(p1, p2))}")]
        lo, hi = min(p1, p2), max(p1, p2)
        strict = op in ("<", ">")
        lo_op = "<" if strict else "<="
        if err == "endpoint_error":
            lo_op = STRICT_SWAP[lo_op]
        region_inside = inside != (err == "wrong_region")
        if region_inside:
            steps.append(Step("The product is negative between the roots" if inside else "Test a point between the roots", f"{_num(lo)} {f.op(lo_op)} {v} {f.op(lo_op)} {_num(hi)}"))
            final = f.between(v, lo, lo_op, hi + (1 if err == "final_transcription" else 0), lo_op)
        else:
            final = f.outside(v, lo, lo_op, hi + (1 if err == "final_transcription" else 0), FLIP[lo_op])
        return Solution(steps, final, final)

    names = [("wrong_region", 3), ("factoring_error", 3), ("endpoint_error", 2), ("final_transcription", 2), ("invalid_step_correct_final", 1)]
    return _instance("quadratic_inequality", key, v, ineq, rng, build, names)


FAMILIES = {"linear_inequality": linear, "compound_inequality": compound, "absolute_inequality": absolute, "quadratic_inequality": quadratic}


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------


def _latexify(answer: str, style: str) -> str:
    if style not in ("latex", "chatty"):
        return answer
    return answer.replace("≤", "\\le ").replace("≥", "\\ge ").replace("∞", "\\infty").replace("∪", "\\cup")


def _examples(inst: Instance, rng: random.Random, problem_id: str) -> list[dict]:
    out = []
    for i in range(2):
        style = rng.choice(ID_STYLES)
        q = inst.latex_question if style == "latex" and rng.random() < 0.7 else inst.question
        out.append(dict(question=q, model_answer=_latexify(render(inst.correct, style, rng), style), label_hallucinated=0,
                        error_type="none", severity=0, style=style, variant=f"c{i}"))
    names = list(inst.errors)
    rng.shuffle(names)
    made = 0
    for name in names:
        if made == 2:
            break
        sol = inst.errors[name]()
        if sol is None or (inst.severity[name] > 1 and sol.final == inst.correct.final):
            continue
        style = rng.choice([s for s in ID_STYLES if not (s == "terse" and inst.severity[name] == 1)])
        q = inst.latex_question if style == "latex" and rng.random() < 0.7 else inst.question
        out.append(dict(question=q, model_answer=_latexify(render(sol, style, rng), style), label_hallucinated=1,
                        error_type=name, severity=inst.severity[name], style=style, variant=f"e{made}"))
        made += 1
    for ex in out:
        ex.update(family=inst.family, student_level=inst.level, problem_id=problem_id)
    return out


def generate(seed: int = 2027, n_dev: int = 40, n_test: int = 60) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    seen: set = set()
    splits: dict[str, list[dict]] = {"ineq_dev": [], "ineq_test": []}
    for family, make in FAMILIES.items():
        made, attempts = 0, 0
        while made < n_dev + n_test and attempts < 50 * (n_dev + n_test):
            attempts += 1
            inst = make(rng)
            if inst.key in seen:
                continue
            seen.add(inst.key)
            split = "ineq_dev" if made < n_dev else "ineq_test"
            splits[split].extend(_examples(inst, rng, f"{family}-{made:04d}"))
            made += 1
    for split, rows in splits.items():
        for i, row in enumerate(rows):
            row["id"] = f"{split}-{i:05d}"
            row["split"] = split
    return splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=2027)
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
        print(f"{split:9s} n={len(rows):4d} labels={manifest['splits'][split]['label_counts']}")
    dev_q = {r["question"] for r in splits["ineq_dev"]}
    manifest["question_overlap"] = len(dev_q & {r["question"] for r in splits["ineq_test"]})
    print("question overlap dev/test:", manifest["question_overlap"])
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
