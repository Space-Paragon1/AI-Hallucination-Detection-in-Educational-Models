"""Verify the answer's *final claim* against a ground truth computed with SymPy.

This is the decisive check: if it fails, the answer is provably wrong, and the result
includes the verified answer so a tutor can correct the student-facing response.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace

import sympy as sp

from backend.app.symbolic.equivalence import (
    SolutionSet,
    decimals_in,
    exprs_equivalent,
    pretty,
    solve_equation,
    solve_system,
    to_complex,
    values_match,
)
from backend.app.symbolic.extract import (
    FinalRegion,
    claims_dne,
    extract_chains,
    extract_final_region,
    extract_math_spans,
    split_steps,
)
from backend.app.symbolic.normalize import normalize_text
from backend.app.symbolic.parser import MathParseError, parse_math
from backend.app.symbolic.problem import Problem
from backend.app.symbolic.school import BaseTask
from backend.app.verifiers.base import FAIL, INCONCLUSIVE, PASS, WARN, Check

_APPROX_RE = re.compile(r"\b(?:close\s+to|about|approximately|approx\.?|roughly|around|nearly)\b|≈", re.I)
_CONSTANT_RE = re.compile(r"\+\s*(?:[CcK]\b|constant)")
_NO_SOLUTION_RE = re.compile(r"\bno\s+(?:real\s+)?solutions?\b|\bnot\s+solvable\b", re.I)
_ALL_REALS_RE = re.compile(r"\ball\s+real\s+numbers\b|\binfinitely\s+many\b|\bevery\s+real\b", re.I)


@dataclass
class FinalResult:
    check: Check
    correction: str | None = None
    claimed: str | None = None
    source: str | None = None
    extra: list[Check] = field(default_factory=list)


@dataclass
class _Value:
    expr: sp.Expr
    text: str

    @property
    def decimals(self) -> int | None:
        return decimals_in(self.text)


def _expand_pm(text: str) -> list[str]:
    for sym, pair in (("±", ("+", "-")), ("∓", ("-", "+")), ("+-", ("+", "-"))):
        if sym in text:
            head, tail = text.split(sym, 1)
            out = []
            for op in pair:
                out.extend(_expand_pm(f"{head}{op}{tail}"))
            return out
    return [text]


def _parse_values(text: str, letters: frozenset[str] = frozenset()) -> list[_Value]:
    values = []
    for span in extract_math_spans(text):
        if re.search(r"(?<![<>!])=(?!=)", span):
            span = re.split(r"(?<![<>!])=(?!=)", span)[-1]
        for candidate in _expand_pm(span):
            try:
                expr = parse_math(candidate, letters)
            except MathParseError:
                continue
            if expr.free_symbols:
                continue
            values.append(_Value(expr, candidate.strip()))
    return values


@dataclass
class _ClaimSet:
    kind: str  # finite | all | none
    values: list[_Value]


def _claim_for_variable(region: str, var: sp.Symbol) -> _ClaimSet | None:
    if _NO_SOLUTION_RE.search(region):
        return _ClaimSet("none", [])
    if _ALL_REALS_RE.search(region):
        return _ClaimSet("all", [])
    v = re.escape(var.name)
    letters = frozenset({var.name})
    # "x = 12", but not the "x = 60" inside "5x = 60" or "(x - 4) = 0".
    assigns = list(re.finditer(rf"(?<![\w.)^]){v}\s*(?:=|≈)\s*", region))
    values: list[_Value] = []
    if assigns:
        for i, m in enumerate(assigns):
            end = assigns[i + 1].start() if i + 1 < len(assigns) else len(region)
            values.extend(_parse_values(region[m.end() : end], letters))
    else:
        m = re.search(rf"(?<![A-Za-z]){v}\s+(?:is|equals|should\s+be|must\s+be|would\s+be)\s+(?:close\s+to\s+|about\s+|approximately\s+)?(?P<rest>.+)", region, re.I)
        if not m and re.search(r"(?<![<>!])=", region) and re.search(rf"(?<![A-Za-z]){v}(?![A-Za-z])", region):
            return None  # an equation in the variable ("x^2 = -4"), not a claimed value
        target = m.group("rest") if m else region
        values = _parse_values(target, letters)
    if not values:
        return None
    return _ClaimSet("finite", values)


def _residual_message(problem: Problem, value: _Value) -> str:
    lhs, rhs = problem.equations[0]
    var = problem.variable
    try:
        lv = sp.nsimplify(lhs.subs(var, value.expr))
        rv = sp.nsimplify(rhs.subs(var, value.expr))
        return (
            f"{var} = {value.text} does not satisfy the equation: the left side becomes "
            f"{pretty(lv)} but the right side is {pretty(rv)}."
        )
    except Exception:
        return f"{var} = {value.text} does not satisfy the equation."


def _verify_equation(problem: Problem, region: FinalRegion) -> FinalResult:
    var = problem.variable
    lhs, rhs = problem.equations[0]
    truth = solve_equation(lhs, rhs, var)
    claim = _claim_for_variable(region.text, var)
    correction = truth.describe(var) if truth.kind != "unknown" else None
    if claim is None:
        return FinalResult(
            Check("final_answer", INCONCLUSIVE, f"Could not find a final value for {var}."),
            correction=correction,
            source=region.source,
        )
    claimed_text = (
        " or ".join(f"{var} = {v.text}" for v in claim.values)
        if claim.kind == "finite"
        else {"none": "no solution", "all": "all real numbers"}[claim.kind]
    )

    def satisfies(value: _Value) -> bool | None:
        try:
            residual = (lhs - rhs).subs(var, value.expr)
        except Exception:
            return None
        num = to_complex(residual)
        if num is None:
            return False  # undefined at the claimed value (e.g. division by zero)
        tol = 1e-9 if value.decimals is None else 10 ** (-value.decimals) * 10
        return abs(num) <= tol * max(1.0, abs(complex(sp.N(rhs.subs(var, value.expr)))))

    if truth.kind == "unknown":
        if claim.kind != "finite":
            return FinalResult(Check("final_answer", INCONCLUSIVE, "Could not solve the equation to verify this claim."), claimed=claimed_text, source=region.source)
        for value in claim.values:
            if satisfies(value) is False:
                return FinalResult(
                    Check("final_answer", FAIL, _residual_message(problem, value), observed=claimed_text),
                    claimed=claimed_text,
                    source=region.source,
                )
        return FinalResult(
            Check("final_answer", PASS, "The claimed value(s) satisfy the equation.", observed=claimed_text),
            claimed=claimed_text,
            source=region.source,
        )

    if truth.kind in ("none", "all"):
        ok = claim.kind == truth.kind
        msg = (
            f"Correct: the equation has {truth.describe(var)}."
            if ok
            else f"The equation has {truth.describe(var)}, but the answer claims {claimed_text}."
        )
        return FinalResult(
            Check("final_answer", PASS if ok else FAIL, msg, expected=correction, observed=claimed_text),
            correction=correction,
            claimed=claimed_text,
            source=region.source,
        )

    if claim.kind != "finite":
        return FinalResult(
            Check("final_answer", FAIL, f"The answer claims {claimed_text}, but the solution is {correction}.", expected=correction, observed=claimed_text),
            correction=correction,
            claimed=claimed_text,
            source=region.source,
        )

    remaining = list(truth.values)
    extraneous: list[_Value] = []
    for value in claim.values:
        for i, t in enumerate(remaining):
            if values_match(value.expr, t, value.decimals):
                remaining.pop(i)
                break
        else:
            # Duplicate statement of an already-matched root is fine.
            if not any(values_match(value.expr, t, value.decimals) for t in truth.values):
                extraneous.append(value)
    if not extraneous and not remaining:
        return FinalResult(
            Check("final_answer", PASS, f"Verified: {correction} satisfies the equation and no solutions are missing.", expected=correction, observed=claimed_text),
            correction=correction,
            claimed=claimed_text,
            source=region.source,
        )
    if extraneous:
        msg = _residual_message(problem, extraneous[0])
        if remaining:
            msg += f" The correct solution is {correction}."
    else:
        missing = " and ".join(f"{var} = {pretty(m)}" for m in remaining)
        msg = f"Incomplete: the equation also has the solution {missing} (full solution: {correction})."
    return FinalResult(
        Check("final_answer", FAIL, msg, expected=correction, observed=claimed_text),
        correction=correction,
        claimed=claimed_text,
        source=region.source,
    )


def _verify_system(problem: Problem, region: FinalRegion, answer_norm: str) -> FinalResult:
    variables = list(problem.variables)
    letters = frozenset(v.name for v in variables)
    truth = solve_system(list(problem.equations), variables)
    correction = ", ".join(f"{v} = {pretty(truth[v])}" for v in variables) if truth else None

    claims: dict[sp.Symbol, _Value] = {}
    pair = re.search(r"\(\s*(-?[\d./]+)\s*,\s*(-?[\d./]+)(?:\s*,\s*(-?[\d./]+))?\s*\)", region.text)
    if pair:
        nums = [g for g in pair.groups() if g is not None]
        if len(nums) == len(variables):
            for v, n in zip(variables, nums, strict=True):
                claims[v] = _Value(parse_math(n), n)
    if len(claims) < len(variables):
        # Last assignment ``v = number`` for every unknown, anywhere in the answer.
        for chain in extract_chains(answer_norm, normalized=True):
            head = chain.sides[0].strip()
            if head in letters:
                vals = _parse_values(chain.sides[-1], letters)
                if vals:
                    claims[sp.Symbol(head)] = vals[0]
    if len(claims) < len(variables):
        return FinalResult(Check("final_answer", INCONCLUSIVE, "Could not find a value for every unknown."), correction=correction, source=region.source)
    claimed_text = ", ".join(f"{v} = {claims[v].text}" for v in variables)
    subs = {v: claims[v].expr for v in variables}
    for lhs, rhs in problem.equations:
        residual = to_complex((lhs - rhs).subs(subs))
        if residual is None or abs(residual) > 1e-6 * max(1.0, abs(to_complex(rhs.subs(subs)) or 1.0)):
            eq_text = f"{pretty(lhs)} = {pretty(rhs)}"
            msg = f"({claimed_text}) does not satisfy {eq_text}."
            if correction:
                msg += f" The solution is {correction}."
            return FinalResult(Check("final_answer", FAIL, msg, expected=correction, observed=claimed_text), correction=correction, claimed=claimed_text, source=region.source)
    return FinalResult(
        Check("final_answer", PASS, f"Verified: ({claimed_text}) satisfies every equation.", expected=correction, observed=claimed_text),
        correction=correction,
        claimed=claimed_text,
        source=region.source,
    )


def _claim_expression(region: FinalRegion, letters: frozenset[str], want_numeric: bool) -> _Value | None:
    for span in extract_math_spans(region.text):
        side = re.split(r"(?<![<>!])(?:=|≈)(?!=)|->", span)[-1].strip()
        if not side or re.search(r"d\s*/\s*d[a-z]|∫|\blim", side):
            continue
        side = _CONSTANT_RE.sub("", side).strip()
        try:
            expr = parse_math(side, letters)
        except MathParseError:
            continue
        if want_numeric and expr.free_symbols:
            continue
        return _Value(expr, side)
    return None


def _realify(expr: sp.Expr, var: sp.Symbol) -> tuple[sp.Expr, sp.Symbol]:
    xr = sp.Symbol(var.name, real=True)
    return expr.xreplace({var: xr}), xr


def _display(expr: sp.Expr) -> str:
    try:
        if sp.count_ops(expr) < 60:
            expr = sp.simplify(expr)
    except Exception:
        pass
    return pretty(expr)


def _calculus_truth(problem: Problem) -> tuple[sp.Expr | None, str | None]:
    var = problem.variable
    expr, xr = _realify(problem.expr, var)
    try:
        if problem.kind == "derivative":
            truth = sp.diff(expr, xr, problem.order)
            if problem.at_point is not None:
                truth = sp.nsimplify(truth.subs(xr, problem.at_point))
            return truth, None
        if problem.kind == "definite_integral":
            a, b = problem.bounds
            truth = sp.integrate(expr, (xr, a, b))
            if truth.has(sp.Integral):
                truth = sp.Integral(expr, (xr, a, b)).evalf(15)
            return truth, None
        if problem.kind == "limit":
            point = problem.point
            if problem.direction == "+-" and point not in (sp.oo, -sp.oo):
                left = sp.limit(expr, xr, point, "-")
                right = sp.limit(expr, xr, point, "+")
                if left != right:
                    return None, "dne"
                truth = right
            else:
                direction = "-" if point == sp.oo else ("+" if point == -sp.oo else problem.direction)
                truth = sp.limit(expr, xr, point, direction)
            if isinstance(truth, sp.AccumBounds) or truth.has(sp.AccumBounds) or truth == sp.zoo:
                return None, "dne"
            return truth, None
    except Exception:
        return None, "error"
    return None, "error"


def _verify_calculus(problem: Problem, region: FinalRegion, answer_norm: str) -> FinalResult:
    var = problem.variable
    letters = frozenset({var.name})
    kind = problem.kind

    if kind == "integral":
        claim = _claim_expression(region, letters, want_numeric=False)
        expr_r, xr = _realify(problem.expr, var)
        try:
            anti = sp.integrate(expr_r, xr)
            correction = None if anti.has(sp.Integral) else f"{_display(anti)} + C"
        except Exception:
            correction = None
        if claim is None:
            return FinalResult(Check("final_answer", INCONCLUSIVE, "Could not find the claimed antiderivative."), correction=correction, source=region.source)
        claim_r = claim.expr.xreplace({var: xr})
        try:
            ok = exprs_equivalent(sp.diff(claim_r, xr), expr_r, real_only=True)
        except Exception:
            ok = None
        extra = []
        if ok and not _CONSTANT_RE.search(region.text) and not re.search(r"\+\s*[CcK]\b", answer_norm[-200:]):
            extra.append(Check("constant", WARN, "The constant of integration (+ C) is missing."))
        if ok is None:
            return FinalResult(Check("final_answer", INCONCLUSIVE, "Could not decide whether the antiderivative is correct.", observed=claim.text), correction=correction, claimed=claim.text, source=region.source, extra=extra)
        if ok:
            msg = f"Verified: differentiating {claim.text} gives back the integrand."
        else:
            try:
                back = pretty(sp.simplify(sp.diff(claim_r, xr)))
            except Exception:
                back = "a different function"
            msg = f"Differentiating the claimed antiderivative {claim.text} gives {back}, not the integrand {pretty(problem.expr)}."
        return FinalResult(
            Check("final_answer", PASS if ok else FAIL, msg, expected=correction, observed=claim.text),
            correction=correction,
            claimed=claim.text,
            source=region.source,
            extra=extra,
        )

    truth, status = _calculus_truth(problem)
    if status == "error":
        return FinalResult(Check("final_answer", INCONCLUSIVE, "SymPy could not compute the ground truth for this problem."), source=region.source)

    if kind == "limit":
        truth_is_dne = status == "dne" or truth in (sp.oo, -sp.oo)
        correction = "the limit does not exist" if status == "dne" else pretty(truth)
        if claims_dne(region.text) or (claims_dne(answer_norm[-160:]) and not re.search(r"\d", region.text)):
            ok = truth_is_dne
            claimed_text = "does not exist"
            msg = (
                "Verified: the limit does not exist (as a finite number)."
                if ok
                else f"The answer says the limit does not exist, but it equals {correction}."
            )
            return FinalResult(Check("final_answer", PASS if ok else FAIL, msg, expected=correction, observed=claimed_text), correction=correction, claimed=claimed_text, source=region.source)
        claim = _claim_expression(region, letters, want_numeric=True)
        if claim is None:
            return FinalResult(Check("final_answer", INCONCLUSIVE, "Could not find the claimed limit value."), correction=correction, source=region.source)
        if status == "dne":
            ok = False
        elif truth in (sp.oo, -sp.oo) or claim.expr in (sp.oo, -sp.oo):
            ok = claim.expr == truth
        else:
            ok = values_match(claim.expr, truth, claim.decimals)
    else:
        want_numeric = kind == "definite_integral" or (kind == "derivative" and problem.at_point is not None)
        claim = _claim_expression(region, letters, want_numeric=want_numeric)
        correction = _display(truth) if truth is not None else None
        if claim is None:
            return FinalResult(Check("final_answer", INCONCLUSIVE, "Could not find the claimed result."), correction=correction, source=region.source)
        if want_numeric:
            ok = values_match(claim.expr, truth, claim.decimals)
        else:
            claim_r, _ = _realify(claim.expr, var)
            truth_r = truth
            ok = exprs_equivalent(claim_r, truth_r, real_only=True)

    label = {
        "derivative": "derivative",
        "definite_integral": "value of the integral",
        "limit": "limit",
    }[kind]
    if ok is None:
        return FinalResult(Check("final_answer", INCONCLUSIVE, f"Could not decide whether the {label} is correct.", observed=claim.text), correction=correction, claimed=claim.text, source=region.source)
    msg = (
        f"Verified: the {label} is {correction}."
        if ok
        else f"The {label} is {correction}, but the answer claims {claim.text}."
    )
    return FinalResult(
        Check("final_answer", PASS if ok else FAIL, msg, expected=correction, observed=claim.text),
        correction=correction,
        claimed=claim.text,
        source=region.source,
    )


def _splits(expr: sp.Expr) -> bool | None:
    """Can this polynomial be factored further over the rationals? None: not a polynomial."""
    symbols = sorted(expr.free_symbols, key=lambda s: s.name)
    if not symbols or not expr.is_polynomial(*symbols):
        return None
    try:
        factors = sp.factor_list(expr)[1]
    except sp.PolynomialError:
        return None
    return sum(power for _, power in factors) > 1


def _common_number(expr: sp.Expr) -> bool:
    """A numeric factor is left inside: 2x - 4."""
    return abs(sp.factor_terms(expr).as_coeff_Mul()[0]) != 1


_NUMBER_OUTSIDE = re.compile(r"(?<![\w^.])\d+\s*\*?\s*[a-z]?\s*\(|\)\s*\*\s*\d")
# "1/2 sqrt(2)" is half of the root, so a number between "/" and the root needs the bracket: 1/(2 sqrt(2)).
_ROOT_BELOW = re.compile(r"/\s*(?:sqrt|\(+[^()/]*sqrt)")


def _wrong_form(problem: Problem, claim: _Value) -> tuple[str, str] | None:
    """An answer equal to the expression but not in the form asked for: (status, why), or None if it is fine."""
    if problem.goal == "rationalize":
        if _ROOT_BELOW.search(claim.text):
            return FAIL, "is equal to the original expression, but its denominator still has a root"
        return None
    if problem.goal != "factor" or not _splits(problem.expr):
        return None
    factors = [f.as_base_exp()[0] for f in sp.Mul.make_args(claim.expr)]
    one_bracket = re.fullmatch(r"\s*-?\d+\s*\*?\s*\(([^()]*(?:\([^()]*\)[^()]*)*)\)\s*", claim.text)  # "2(x^2 + 10x + 24)"
    if any(_splits(f) for f in factors):
        if isinstance(claim.expr, sp.Add) and "(" in claim.text and not one_bracket:
            return INCONCLUSIVE, "is equal to the original expression, but it is not clear whether it is fully factored"
        return FAIL, "is equal to the original expression, but it is not fully factored"
    # SymPy multiplies "2(x - 1)" out, so a number written before a bracket is looked for in the text.
    if any(f.free_symbols and _common_number(f) for f in factors) and not _NUMBER_OUTSIDE.search(claim.text):
        return INCONCLUSIVE, "is equal to the original expression, but a common number can still be taken out of a bracket"
    return None


def _verify_base(problem: Problem, region: FinalRegion, answer: str) -> FinalResult:
    """The digits of a number in another base: "5623", "5623_7", "5623 (base 7)", "0x7EA"."""
    task = problem.payload
    correction = f"{task.digits} (base {task.base})"
    text = region.text.translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")) if "_" in region.text else _SUBSCRIPTS.sub(
        lambda m: "_" + m.group(0).translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")), region.text)
    if re.fullmatch(r"\s*(?:0x)?[0-9a-f]+\s*\.?\s*", text) and task.base > 10:
        text = re.sub(r"[a-f]", lambda m: m.group(0).upper(), text)
    if task.base in (2, 16):
        text = re.sub(r"(?<![\w])((?:[0-9A-F]{4}|[01]{1,3})(?:\s[0-9A-F]{4})+)(?!\w)", lambda m: m.group(1).replace(" ", ""), text)
    claims = []
    for m in _BASE_CLAIM.finditer(text):
        base = next((int(b) for b in (m.group("sub"), m.group("base")) if b), None)
        if base in (None, task.base):
            claims.append((m.group("digits").upper().lstrip("0") or "0", base))
    named = [d for d, b in claims if b == task.base]
    digits = named or [d for d, _ in claims]
    if not digits:
        return FinalResult(Check("final_answer", INCONCLUSIVE, "Could not find the claimed number."), correction=correction, source=region.source)
    claimed = digits[-1]
    ok = claimed == task.digits
    unclear = region.source in ("last_relation", "last_line") and re.search(rf"(?<![\w.]){task.digits}(?![\w.]*\w)", answer)
    if not ok and (task.digits in digits or unclear):
        # "1101 (check: 8 + 4 + 1 = 13)": the right digits are there, so which number is the answer is not clear.
        return FinalResult(Check("final_answer", INCONCLUSIVE, "The final answer states several numbers.", observed=claimed),
                           correction=correction, claimed=claimed, source=region.source)
    msg = f"Verified: the {problem.goal} is {task.digits}." if ok else f"The {problem.goal} is {task.digits}, but the answer claims {claimed}."
    return FinalResult(Check("final_answer", PASS if ok else FAIL, msg, expected=correction, observed=claimed),
                       correction=correction, claimed=claimed, source=region.source)


_SUBSCRIPTS = re.compile(r"[₀-₉]+")
_BASE_CLAIM = re.compile(
    r"(?<![\w.])(?<!base )(?<!base-)(?:0[xbo])?(?P<digits>\d[0-9A-F]*|[A-F]+\d[0-9A-F]*|[A-F]{2,})(?![\w.]*[g-zG-Z])(?![\d.]*\s*%)"
    r"(?:_\s*[{(]?\s*(?P<sub>\d+)\s*[)}]?|\s*,?\s*\(?\s*(?:in\s+)?base[- ]\s*(?P<base>\d+)\s*\)?)?"
)


def _verify_expression(problem: Problem, region: FinalRegion) -> FinalResult:
    letters = frozenset(v.name for v in problem.variables)
    numeric = problem.kind == "evaluate"
    if problem.goal == "factor":  # "the factors are (x + 2) and (x + 3)": their product is the claim
        region = replace(region, text=re.sub(r"\)\s*(?:,\s*and|,|and)\s*\(", ")(", region.text))
    claim = _claim_expression(region, letters, want_numeric=numeric)
    truth = problem.expr
    if numeric:
        correction = pretty(truth)
    elif problem.goal == "expand":
        correction = pretty(sp.expand(truth))
    elif problem.goal == "factor":
        correction = pretty(sp.factor(truth))
    else:
        correction = _display(truth)
    if claim is None:
        return FinalResult(Check("final_answer", INCONCLUSIVE, "Could not find the claimed result."), correction=correction, source=region.source)
    ok = values_match(claim.expr, truth, claim.decimals) if numeric else exprs_equivalent(claim.expr, truth, real_only=True)
    if ok is None:
        return FinalResult(Check("final_answer", INCONCLUSIVE, "Could not decide whether the result is correct.", observed=claim.text), correction=correction, claimed=claim.text, source=region.source)
    form = _wrong_form(problem, claim) if ok else None
    if form:
        return FinalResult(Check("final_answer", form[0], f"{claim.text} {form[1]}. The full answer is {correction}.", expected=correction,
                                 observed=claim.text), correction=correction, claimed=claim.text, source=region.source)
    noun = "value" if numeric else "simplified expression"
    msg = (
        f"Verified: {claim.text} is equal to the original expression."
        if ok
        else f"The {noun} should be {correction}, but the answer claims {claim.text}."
    )
    return FinalResult(
        Check("final_answer", PASS if ok else FAIL, msg, expected=correction, observed=claim.text),
        correction=correction,
        claimed=claim.text,
        source=region.source,
    )


def _numeric_candidates(text: str, letters: frozenset[str], keep_assignments: bool) -> list[_Value]:
    """Every number the text states, in order (the last side of each relation). Unless the goal is the
    value of a variable, an assignment such as "y = -2" is a step towards the value, not the claim."""
    out: list[_Value] = []
    for span in extract_math_spans(text):
        sides = re.split(r"(?<![<>!])(?:=|≈)(?!=)", span)
        if not keep_assignments and len(sides) == 2 and re.fullmatch(r"\s*[A-Za-z]\s*", sides[0]):
            continue
        side = sides[-1].strip()
        if not side:
            continue
        try:
            expr = parse_math(side, letters)
        except MathParseError:
            continue
        if not expr.free_symbols:
            out.append(_Value(expr, side))
    return out


def _verify_value(problem: Problem, region: FinalRegion, answer_norm: str = "") -> FinalResult:
    """A single number computed from the question: the last number of the final region is the claim.

    "x = 8 or x = -14, so the sum is -6" ends with the claim. When the last number is wrong but an
    earlier one in the same region is right ("the sum is -6 and the product is -112"), the region is
    ambiguous and nothing is decided."""
    truth = problem.expr
    correction = pretty(truth)
    letters = frozenset(v.name for v in problem.variables)
    keep = bool(problem.variables)
    candidates = _numeric_candidates(region.text, letters, keep)
    if not candidates and answer_norm:
        # The region stopped at an assignment ("the value at y = 2/3, which is -82/27"): read the last step.
        steps = split_steps(answer_norm)
        candidates = _numeric_candidates(steps[-1], letters, keep) if steps else []
    if not candidates:
        return FinalResult(Check("final_answer", INCONCLUSIVE, "Could not find the claimed value."), correction=correction, source=region.source)
    claim = candidates[-1]
    ok = values_match(claim.expr, truth, claim.decimals)
    if ok is None:
        return FinalResult(Check("final_answer", INCONCLUSIVE, "Could not decide whether the value is correct.", observed=claim.text), correction=correction, claimed=claim.text, source=region.source)
    if not ok and any(values_match(c.expr, truth, c.decimals) for c in candidates[:-1]):
        return FinalResult(Check("final_answer", INCONCLUSIVE, "The final answer states several values.", observed=claim.text), correction=correction, claimed=claim.text, source=region.source)
    msg = f"Verified: the {problem.goal} is {correction}." if ok else f"The {problem.goal} is {correction}, but the answer claims {claim.text}."
    return FinalResult(
        Check("final_answer", PASS if ok else FAIL, msg, expected=correction, observed=claim.text),
        correction=correction,
        claimed=claim.text,
        source=region.source,
    )


def verify_final_answer(problem: Problem, answer: str) -> FinalResult:
    if problem.kind == "unknown":
        return FinalResult(
            Check("final_answer", INCONCLUSIVE, "This problem type is not supported by the symbolic verifiers.")
        )
    if problem.kind == "inequality":
        from backend.app.verifiers.inequality import verify_inequality_final

        try:
            return verify_inequality_final(problem, answer)
        except (MathParseError, ValueError, TypeError, ZeroDivisionError, NotImplementedError, RecursionError) as exc:
            return FinalResult(Check("final_answer", INCONCLUSIVE, f"Verification error: {type(exc).__name__}."))
    if problem.kind == "trig":
        from backend.app.symbolic.trig import TrigAbstain
        from backend.app.verifiers.trig import verify_trig_final

        try:
            return verify_trig_final(problem, answer)
        except (TrigAbstain, MathParseError, ValueError, TypeError, ZeroDivisionError, NotImplementedError, RecursionError) as exc:
            return FinalResult(Check("final_answer", INCONCLUSIVE, f"Verification error: {type(exc).__name__}."))
    if problem.kind == "identity":
        from backend.app.verifiers.identity import verify_identity_final

        try:
            return verify_identity_final(problem, answer)
        except (MathParseError, ValueError, TypeError, ZeroDivisionError, NotImplementedError, RecursionError) as exc:
            return FinalResult(Check("final_answer", INCONCLUSIVE, f"Verification error: {type(exc).__name__}."))
    if problem.kind == "matrix":
        from backend.app.verifiers.matrix import verify_matrix_final

        try:
            return verify_matrix_final(problem, answer)
        except (MathParseError, ValueError, TypeError, ZeroDivisionError, NotImplementedError, RecursionError,
                AttributeError, sp.MatrixError) as exc:
            return FinalResult(Check("final_answer", INCONCLUSIVE, f"Verification error: {type(exc).__name__}."))
    answer_norm = normalize_text(answer)
    targets = frozenset(v.name for v in problem.variables) if problem.kind in ("equation", "system", "value") else frozenset()
    region = extract_final_region(answer, targets)
    if region is None or not region.text:
        return FinalResult(Check("final_answer", INCONCLUSIVE, "The answer does not state a final result."))
    try:
        if problem.kind == "equation":
            result = _verify_equation(problem, region)
        elif problem.kind == "system":
            result = _verify_system(problem, region, answer_norm)
        elif problem.kind in ("derivative", "integral", "definite_integral", "limit"):
            result = _verify_calculus(problem, region, answer_norm)
        elif problem.kind == "value" and isinstance(problem.payload, BaseTask):
            result = _verify_base(problem, region, answer_norm)
        elif problem.kind in ("value", "word"):
            result = _verify_value(problem, region, answer_norm)
        else:
            result = _verify_expression(problem, region)
    except (MathParseError, ValueError, TypeError, ZeroDivisionError, NotImplementedError, RecursionError) as exc:
        return FinalResult(Check("final_answer", INCONCLUSIVE, f"Verification error: {type(exc).__name__}."), source=region.source)

    if (
        result.check.status == PASS
        and problem.kind in ("equation", "evaluate", "system", "value", "word")
        and _APPROX_RE.search(region.text)
    ):
        result.extra.append(
            Check("hedging", WARN, "The final answer is stated approximately although the exact value is known.")
        )
    return result


__all__ = ["FinalResult", "SolutionSet", "verify_final_answer"]
