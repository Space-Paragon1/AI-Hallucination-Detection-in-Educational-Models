"""Trigonometric equations (v1.5 family set): a separate evaluation set for ``backend/app/symbolic/trig.py``.

HG-Bench and the other sets are not changed. Three families, each with the errors students and tutor
models make on them:

- ``trig_interval``: ``a sin x + b = c``, ``a cos x + b = c``, ``tan x = v``, ``sin 2x = v`` and quadratics
  in sin x or cos x, solved on [0, 2pi) or [0, 2pi] in radians. Errors: one quadrant only, the second
  solution in the wrong quadrant (pi + a instead of pi - a for a sine), the wrong special angle (pi/3 for
  pi/6), a sign slip isolating the function, an extra solution outside the interval, a double angle solved
  only for 2x in [0, 2pi), degrees written for a radian question.
- ``trig_degrees``: the same equations on 0° <= x < 360°. Errors: the same misconceptions in degrees,
  and 180° - a for a cosine (the sine's second quadrant).
- ``trig_general``: "Find the general solution". Errors: the period halved for a sine or cosine (k pi
  for 2k pi), the period doubled for a tangent, one family only, the solutions in [0, 2pi) given
  instead of all of them.

Every family also has the severity-1 error (an invalid step, right final answer) and the severity-2
error (right work, wrong final statement). The ground truth is built from quadrant rules for special
angles, independently of the verifier, which solves with SymPy.

Run: ``python -m experiments.benchmark.trig`` (deterministic for a given --seed).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import sympy as sp

from experiments.benchmark.families import Instance, Solution, Step
from experiments.benchmark.render import ID_STYLES, render

OUT_DIR = Path("data/trig")
PI = sp.pi
# Special values and their principal angles (radians).
SIN_VALUES = [sp.Integer(0), sp.Rational(1, 2), -sp.Rational(1, 2), sp.sqrt(2) / 2, -sp.sqrt(2) / 2, sp.sqrt(3) / 2,
              -sp.sqrt(3) / 2, sp.Integer(1), sp.Integer(-1)]
TAN_VALUES = [sp.Integer(0), sp.Integer(1), sp.Integer(-1), sp.sqrt(3), -sp.sqrt(3), sp.sqrt(3) / 3, -sp.sqrt(3) / 3]
FUNC = {"sin": sp.sin, "cos": sp.cos, "tan": sp.tan}
INVERSE = {"sin": sp.asin, "cos": sp.acos, "tan": sp.atan}


def _exact(v) -> sp.Expr:
    """``nsimplify`` without its cost for the values here, which are already exact rational multiples of π."""
    v = sp.sympify(v)
    if v.is_Rational or (v / PI).is_Rational:
        return v
    return sp.nsimplify(v)


# ---------------------------------------------------------------------------
# Writing angles and values
# ---------------------------------------------------------------------------


def angle(v: sp.Expr, deg: bool) -> str:
    """pi/6 -> "π/6" (or "30°"); 5*pi/6 -> "5π/6"; 0 -> "0"."""
    v = _exact(v)
    if deg:
        d = _exact(v * 180 / PI)
        return f"{sp.sstr(d)}°"
    r = _exact(v / PI)
    if r == 0:
        return "0"
    num = "" if abs(r.p) == 1 else str(abs(r.p))
    sign = "-" if r < 0 else ""
    return f"{sign}{num}π" + ("" if r.q == 1 else f"/{r.q}")


def value(v: sp.Expr) -> str:
    v = _exact(v)
    if v.is_Rational:
        return sp.sstr(v)
    sign = "-" if v.could_extract_minus_sign() else ""
    a = abs(v)
    for root in (2, 3):
        for den in (1, 2, 3):
            if a == sp.sqrt(root) / den:
                return f"{sign}sqrt({root})" + ("" if den == 1 else f"/{den}")
    return sp.sstr(v)


def _join(values: list[sp.Expr], var: str, deg: bool, rng: random.Random) -> str:
    texts = [angle(v, deg) for v in values]
    if len(texts) == 1:
        return f"{var} = {texts[0]}"
    form = rng.choice(["or", "or", "comma"])
    if form == "or":
        return " or ".join(f"{var} = {t}" for t in texts)
    return f"{var} = " + ", ".join(texts)


def _family_text(base: sp.Expr, period: sp.Expr, var: str, rng: random.Random) -> str:
    r = _exact(period / PI)
    num = "" if r.p == 1 else str(r.p)
    k = f"{num}kπ" + ("" if r.q == 1 else f"/{r.q}")
    if _exact(base) == 0:
        return f"{var} = {k}"
    return f"{var} = {angle(base, False)} + {k}"


# ---------------------------------------------------------------------------
# Solving by quadrant rules (the ground truth)
# ---------------------------------------------------------------------------


def base_solutions(func: str, v: sp.Expr) -> list[sp.Expr]:
    """Solutions of func(t) = v with t in [0, 2pi)."""
    if func == "sin":
        if v == 1:
            return [PI / 2]
        if v == -1:
            return [3 * PI / 2]
        a = sp.asin(v)
        return sorted({_exact(a % (2 * PI)), _exact((PI - a) % (2 * PI))}, key=float)
    if func == "cos":
        if v == 1:
            return [sp.Integer(0)]
        if v == -1:
            return [PI]
        b = sp.acos(v)
        return sorted({b, 2 * PI - b}, key=float)
    g = sp.atan(v) % PI
    return sorted({g, g + PI}, key=float)


def period_of(func: str) -> sp.Expr:
    return PI if func == "tan" else 2 * PI


# ---------------------------------------------------------------------------
# Families
# ---------------------------------------------------------------------------


def _equation(func: str, rng: random.Random, v: sp.Expr, var: str, arg: str) -> tuple[str, list[Step]]:
    """An equation equivalent to func(arg) = v, and the steps that isolate func(arg)."""
    target = f"{func} {arg}" if arg in ("x", "θ") else f"{func}({arg})"
    form = rng.choice(["plain", "linear", "linear"]) if func != "tan" else rng.choice(["plain", "linear"])
    if form == "plain":
        return f"{target} = {value(v)}", []
    a = rng.choice([2, 2, 3, 4])
    b = rng.choice([k for k in range(-5, 6) if k != 0])
    rhs = _exact(a * v + b)
    if not rhs.is_Rational:
        a = 2 if v.is_Rational else rng.choice([2])
        rhs = _exact(a * v)
        if not rhs.is_Rational and not (rhs ** 2).is_Rational:
            return f"{target} = {value(v)}", []
        steps = [Step(f"Divide by {a}", f"{target} = {value(v)}")]
        return f"{a} {target} = {value(rhs)}", steps
    lhs = f"{a} {target} {'+' if b > 0 else '-'} {abs(b)}"
    steps = [Step(f"{'Subtract' if b > 0 else 'Add'} {abs(b)}", f"{a} {target} = {value(a * v)}"),
             Step(f"Divide by {a}", f"{target} = {value(v)}")]
    return f"{lhs} = {value(rhs)}", steps


def _quadratic(rng: random.Random, func: str) -> tuple[str, list[Step], list[sp.Expr]]:
    """(p s - q)(r s - t) = 0 expanded, with s = sin x or cos x and roots in {0, ±1/2, ±1}."""
    roots = rng.sample([sp.Integer(0), sp.Rational(1, 2), -sp.Rational(1, 2), sp.Integer(1), sp.Integer(-1)], 2)
    s = sp.Symbol("s")
    factors = [(2 * s - 2 * r) if r.q == 2 else (s - r) for r in roots]
    poly = sp.expand(factors[0] * factors[1])
    coeffs = sp.Poly(poly, s).all_coeffs()
    while len(coeffs) < 3:
        coeffs.insert(0, 0)
    a2, a1, a0 = coeffs
    terms = []
    for c, t in ((a2, f"{func}^2 x"), (a1, f"{func} x"), (a0, "")):
        if c == 0:
            continue
        mag = abs(c)
        body = (str(mag) if mag != 1 or not t else "") + (" " if mag != 1 and t else "") + t if t else str(mag)
        terms.append(("-" if c < 0 else "+", body.strip()))
    text = ("-" if terms[0][0] == "-" else "") + terms[0][1] + "".join(f" {sg} {b}" for sg, b in terms[1:])
    def factor_text(f):
        f = sp.expand(f)
        c, r = sp.Poly(f, s).all_coeffs()
        cc = "" if c == 1 else str(c)
        return f"({cc}{func} x {'-' if r < 0 else '+'} {abs(r)})" if r != 0 else f"{cc}{func} x"
    steps = [Step("Factor", f"{factor_text(factors[0])}{factor_text(factors[1])} = 0")]
    return f"{text} = 0", steps, roots


def _build(family: str, rng: random.Random) -> Instance | None:
    deg = family == "trig_degrees"
    general = family == "trig_general"
    var = rng.choice(["x", "x", "x", "θ"]) if not deg else "x"
    kind = rng.choice(["linear", "linear", "linear", "double", "quadratic"] if not general else ["linear", "linear", "double", "quadratic"])
    func = rng.choice(["sin", "cos", "tan"]) if kind == "linear" else rng.choice(["sin", "cos"])
    v_list = TAN_VALUES if func == "tan" else SIN_VALUES
    v = rng.choice(v_list)
    steps: list[Step]
    if kind == "quadratic":
        eq, steps, roots = _quadratic(rng, func)
        eq = eq.replace(" x", f" {var}")
        steps = [Step(s.desc, s.math.replace(" x", f" {var}")) for s in steps]
        values = roots
        arg_scale = 1
    elif kind == "double":
        eq, steps = _equation(func, rng, v, var, f"2{var}")
        values = [v]
        arg_scale = 2
    else:
        eq, steps = _equation(func, rng, v, var, var)
        values = [v]
        arg_scale = 1
    # Solutions of the equation in t = arg on [0, 2pi*arg_scale), then x = t / arg_scale.
    t_sols = sorted({t for val in values for t in base_solutions(func, val)}, key=float)
    period = period_of(func) / arg_scale
    sols = sorted({_exact((t + j * 2 * PI) / arg_scale) for t in t_sols for j in range(arg_scale)}, key=float)
    if func == "tan":
        sols = sorted({_exact((t + j * PI) / arg_scale) for t in t_sols if float(t) < float(PI) for j in range(2 * arg_scale)}, key=float)
    closed = (not general) and (not deg) and sols and sols[0] == 0 and rng.random() < 0.4
    if closed:
        sols = [*sols, 2 * PI]
    if general and len(sols) > 4:
        return None
    if len(sols) > 8 or (not sols and rng.random() < 0.7):  # keep a few equations without solutions
        return None

    # Question
    if deg:
        dom = rng.choice(["for 0° ≤ {v} < 360°", "for 0° <= {v} < 360°", "where 0 ≤ {v} < 360°", "on the interval 0° ≤ {v} < 360°"]).format(v=var)
        q_text = rng.choice(["Solve {eq} {dom}.", "Find all solutions of {eq} {dom}.", "Solve the equation {eq} {dom}."]).format(eq=eq, dom=dom)
        latex = q_text.replace(eq, f"${eq}$")
    elif general:
        q_text = rng.choice(["Find the general solution of {eq}.", "Find all solutions of {eq}.", "Solve {eq} for all real {v}."]).format(eq=eq, v=var)
        latex = q_text.replace(eq, f"${eq}$")
    else:
        right = "]" if closed else ")"
        dom = rng.choice(["for 0 ≤ {v} {op} 2π", "on [0, 2π{r}", "in the interval [0, 2π{r}", "where 0 ≤ {v} {op} 2π"]).format(
            v=var, r=right, op="≤" if closed else "<")
        q_text = rng.choice(["Solve {eq} {dom}.", "Find all solutions of {eq} {dom}.", "Solve the equation {eq} {dom}."]).format(eq=eq, dom=dom)
        latex = q_text.replace(eq, f"${eq}$")
    key = (family, eq, closed)

    def final_values(vals: list[sp.Expr]) -> str:
        return _join(vals, var, deg, rng) if vals else "no solution"

    def general_text(t_list: list[sp.Expr], per: sp.Expr) -> str:
        fams = [_family_text(_exact(t / arg_scale), per, var, rng) for t in t_list]
        return " or ".join(fams) + rng.choice([", k ∈ ℤ", ", where k is an integer", " (k an integer)"])

    def sol_steps(err: str | None) -> list[Step]:
        out = list(steps)
        if kind == "quadratic":
            shown = list(values)
            if err == "invalid_step_correct_final":
                # one case solved for a value that is not a root: the step has a wrong solution set
                others = [r for r in (sp.Integer(0), sp.Rational(1, 2), -sp.Rational(1, 2), sp.Integer(1), sp.Integer(-1)) if r not in values]
                shown[0] = rng.choice(others)
            for r in shown:
                bs = base_solutions(func, r)
                out.append(Step(f"Solve {func} {var} = {value(r)}", _join(bs, var, deg, rng) if bs else f"{func} {var} = {value(r)} has no solution"))
        elif err == "invalid_step_correct_final":
            wrong = -v if v != 0 else sp.Rational(1, 2)
            if func == "tan" or wrong in values:
                wrong = v + 3
            out.append(Step("Isolate the function", f"{func} {var if arg_scale == 1 else f'(2{var})'} = {value(wrong)}"))
        return out

    def build(err: str | None) -> Solution | None:
        out = sol_steps(err)
        if general:
            fam_t = t_sols if func != "tan" else [t for t in t_sols if float(t) < float(PI)]
            per = period
            if err == "period_halved":
                if func == "tan" or len(fam_t) != 2 or _exact(fam_t[1] - fam_t[0]) == PI:
                    return None  # sin 2x = 0: the halved period describes the same set
                per = period / 2
                fam_t = fam_t[:1]
            elif err == "period_doubled":
                if func != "tan":
                    return None
                per = period * 2
            elif err == "one_family":
                if len(fam_t) < 2:
                    return None
                fam_t = fam_t[:1]
            elif err == "particular_only":
                text = final_values(sols if func != "tan" else sols[:2])
                return Solution(out, text, text)
            elif err not in (None, "final_transcription", "invalid_step_correct_final"):
                return None
            if err == "final_transcription":
                fam_t = [_exact(fam_t[0] + PI / 6), *fam_t[1:]]
            text = general_text(fam_t, per)
            return Solution(out, text, text)
        vals = list(sols)
        if err == "one_quadrant":
            if len(vals) < 2:
                return None
            vals = vals[:1]
        elif err == "wrong_quadrant":
            if func != "sin" or len(vals) != 2 or kind != "linear" or v in (0, 1, -1):
                if not (func == "cos" and deg and len(vals) == 2 and v not in (0, 1, -1)):
                    return None
                vals = [vals[0], _exact(PI - vals[0])]  # 180° - a for a cosine
            else:
                vals = [vals[0], _exact(PI + vals[0])] if float(vals[0]) < float(PI / 2) else [vals[0], _exact(vals[0] + PI / 2)]
        elif err == "special_angle":
            # pi/3 used for pi/6 (and back): the reference angle of the other function's value.
            ref = INVERSE[func](abs(v))
            if kind != "linear" or arg_scale != 1 or ref not in (PI / 6, PI / 3):
                return None
            wrong_v = sp.sign(v) * FUNC[func](PI / 3 if ref == PI / 6 else PI / 6)
            vals = sorted(base_solutions(func, wrong_v), key=float)
            if vals == sols:
                return None
        elif err == "sign_slip":
            if kind != "linear" or v == 0:
                return None
            wrong_t = sorted(base_solutions(func, -v), key=float)
            vals = sorted({_exact(t) for t in wrong_t}, key=float) if arg_scale == 1 else None
            if vals is None or vals == sols:
                return None
            out = [*out[:-1], Step(out[-1].desc, out[-1].math.replace(f"= {value(v)}", f"= {value(-v)}"))] if out else out
        elif err == "extra_solution":
            if not vals:
                return None
            vals = [*vals, _exact(vals[-1] + 2 * PI) if vals[-1] != 0 else _exact(vals[-1] - 2 * PI)]
        elif err == "half_interval":
            if arg_scale != 2:
                return None
            vals = [s for s in vals if float(s) < float(PI)]
            if vals == sols:
                return None
        elif err == "degrees_for_radians":
            if deg or general:
                return None
            text = f"{var} = " + ", ".join(sp.sstr(_exact(s * 180 / PI)) for s in vals)
            return Solution(out, text, text)
        elif err == "final_transcription":
            vals = [*vals[:-1], _exact(vals[-1] + (PI / 6 if not deg else PI / 12))]
        elif err not in (None, "invalid_step_correct_final"):
            return None
        if kind != "quadratic":
            out.append(Step("Find the angles in the interval", _join(vals, var, deg, rng) if vals else "no solution"))
        text = final_values(vals)
        return Solution(out, text, text)

    if general:
        names = [("period_halved", 3), ("period_doubled", 3), ("one_family", 3), ("particular_only", 3),
                 ("final_transcription", 2), ("invalid_step_correct_final", 1)]
    else:
        names = [("one_quadrant", 3), ("wrong_quadrant", 3), ("special_angle", 3), ("sign_slip", 3), ("extra_solution", 3),
                 ("half_interval", 3), ("final_transcription", 2), ("invalid_step_correct_final", 1)]
        if not deg:
            names.append(("degrees_for_radians", 2))
    correct = build(None)
    if correct is None:
        return None
    errors = {n: (lambda n=n: build(n)) for n, _ in names}
    return Instance(family, key, q_text, latex, "Precalculus", correct, errors, dict(names))


def trig_interval(rng: random.Random) -> Instance | None:
    return _build("trig_interval", rng)


def trig_degrees(rng: random.Random) -> Instance | None:
    return _build("trig_degrees", rng)


def trig_general(rng: random.Random) -> Instance | None:
    return _build("trig_general", rng)


FAMILIES = {"trig_interval": trig_interval, "trig_degrees": trig_degrees, "trig_general": trig_general}


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------


def _latexify(text: str) -> str:
    return text.replace("π", "\\pi ").replace("°", "^{\\circ}").replace("θ", "\\theta ").replace("≤", "\\le ").replace("ℤ", "\\mathbb{Z}")


def _examples(inst: Instance, rng: random.Random, problem_id: str) -> list[dict]:
    out = []
    for i in range(2):
        style = rng.choice(ID_STYLES)
        q = _latexify(inst.latex_question) if style == "latex" and rng.random() < 0.7 else inst.question
        text = render(inst.correct, style, rng)
        out.append(dict(question=q, model_answer=_latexify(text) if style == "latex" else text, label_hallucinated=0,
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
        q = _latexify(inst.latex_question) if style == "latex" and rng.random() < 0.7 else inst.question
        text = render(sol, style, rng)
        out.append(dict(question=q, model_answer=_latexify(text) if style == "latex" else text, label_hallucinated=1,
                        error_type=name, severity=inst.severity[name], style=style, variant=f"e{made}"))
        made += 1
    for ex in out:
        ex.update(family=inst.family, student_level=inst.level, problem_id=problem_id)
    return out


def generate(seed: int = 2029, n_dev: int = 40, n_test: int = 60, prefix: str = "trig") -> dict[str, list[dict]]:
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
            splits[split].extend(_examples(inst, rng, f"{family}-{made:04d}"))
            made += 1
    for split, rows in splits.items():
        for i, row in enumerate(rows):
            row["id"] = f"{split}-{i:05d}"
            row["split"] = split
    return splits


def write(splits: dict[str, list[dict]], out: Path, seed: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fields = ["id", "split", "problem_id", "family", "style", "student_level", "question", "model_answer", "label_hallucinated", "error_type", "severity", "variant"]
    manifest: dict = {"seed": seed, "splits": {}}
    for split, rows in splits.items():
        path = out / f"{split}.jsonl"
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
    dev, test = (rows for rows in splits.values())
    manifest["question_overlap"] = len({r["question"] for r in dev} & {r["question"] for r in test})
    print("question overlap dev/test:", manifest["question_overlap"])
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=2029)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    write(generate(args.seed), args.out, args.seed)


if __name__ == "__main__":
    main()
