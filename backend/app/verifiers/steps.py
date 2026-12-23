"""Verify the *work*: every relation the answer writes down, in order.

Three kinds of claims are checked:

* **Arithmetic claims** (no unknowns on either side, e.g. ``12 / 2 = 5``): must be equal.
* **Rewrites** (both sides are expressions that should be identical, e.g.
  ``3(x - 2) = 3x - 6`` inside a chain, or ``d/dx(x^3) = 3x^{3-1} = 3x^2``): must be equivalent.
* **Equation transformations** (equation-solving problems): each new equation must have the
  same solution set as the previous one. The first transformation that changes the solution
  set is where the reasoning went wrong (later steps usually propagate the error consistently).

For systems of equations, each derived equation must hold at the system's true solution.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import sympy as sp

from backend.app.symbolic.equivalence import (
    SolutionSet,
    decimals_in,
    exprs_equivalent,
    pretty,
    relate_solution_sets,
    solve_equation,
    solve_system,
    to_complex,
    values_match,
)
from backend.app.symbolic.extract import Chain, extract_chains, split_steps, step_paragraphs
from backend.app.symbolic.normalize import normalize_text
from backend.app.symbolic.parser import MathParseError, parse_math
from backend.app.symbolic.problem import Problem
from backend.app.symbolic.school import BaseTask
from backend.app.verifiers.base import FAIL, WARN, Check

_CALC_NOTATION = re.compile(r"d\s*/\s*d\s*[a-z]|\bd[a-z]\b\s*$|∫|\blim\b|'|_")
_NAMED = re.compile(r"^(?:[A-Za-z]'*\s*\(\s*[a-z0-9.\-]+\s*\)|[A-Za-z]'+|dy\s*/\s*dx)$")
_FUNC_CALL = re.compile(r"(?<![A-Za-z])([A-Za-z])'*\s*\(")


@dataclass
class _Side:
    text: str
    expr: sp.Expr | None
    integrand: sp.Expr | None = None  # for "∫ f dx" sides: the claim is d/dx(other side) == f
    int_var: sp.Symbol | None = None


@dataclass
class StepReport:
    checks: list[Check]
    verified_steps: set[int]
    failed_steps: set[int]
    n_relations: int
    n_checked: int


def _letters(problem: Problem) -> frozenset[str]:
    names = {v.name for v in problem.variables}
    if problem.variable is not None:
        names.add(problem.variable.name)
    return frozenset(names)


_DERIV_OP = re.compile(r"d\s*/\s*d\s*([a-z])\s*([\[(])")
_INTEGRAL_SIDE = re.compile(r"^∫\s*(?P<f>.+?)\s*d\s*(?P<v>[a-z])$")


def _expand_derivative_operators(text: str, letters: frozenset[str]) -> str | None:
    """Replace every ``d/dx[...]`` with the derivative it denotes, so the side becomes checkable."""
    for _ in range(8):
        m = _DERIV_OP.search(text)
        if not m:
            return text
        open_idx = m.end() - 1
        close = {"[": "]", "(": ")"}[m.group(2)]
        depth = 0
        for j in range(open_idx, len(text)):
            if text[j] == m.group(2):
                depth += 1
            elif text[j] == close:
                depth -= 1
                if depth == 0:
                    break
        else:
            return None
        inner = text[open_idx + 1 : j]
        var = m.group(1)
        try:
            derivative = sp.diff(parse_math(inner, letters | {var}), sp.Symbol(var))
        except (MathParseError, ValueError, TypeError):
            return None
        rendered = pretty(derivative).replace("Abs(", "abs(")
        text = f"{text[: m.start()]}({rendered}){text[j + 1 :]}"
    return None


def _parse_integral_side(text: str, problem: Problem) -> _Side | None:
    m = _INTEGRAL_SIDE.match(text.strip())
    if not m:
        return None
    letters = _letters(problem) | {m.group("v")}
    try:
        integrand = parse_math(m.group("f"), letters)
    except MathParseError:
        return None
    return _Side(text, None, integrand=integrand, int_var=sp.Symbol(m.group("v")))


def _parse_side(text: str, problem: Problem, allow_bare: bool = False) -> sp.Expr | None:
    """``allow_bare``: a lone letter is an expression (``d/dx[x^2/2] = x``), not a label."""
    text = text.strip()
    if _DERIV_OP.search(text) and "∫" not in text:
        expanded = _expand_derivative_operators(text, _letters(problem))
        if expanded is None:
            return None
        text = expanded
    if not text or _CALC_NOTATION.search(text) or _NAMED.match(text):
        return None
    letters = _letters(problem)
    for m in _FUNC_CALL.finditer(text):
        # f(x), F(1): function notation, not multiplication -- unless the letter is an unknown.
        if m.group(1) not in letters and m.group(1).lower() not in {"e"}:
            return None
    if not allow_bare and problem.kind not in ("equation", "system") and re.fullmatch(r"[A-Za-z]", text):
        return None  # "y = 3x^2" names the function; "x = 2" states an evaluation point
    try:
        expr = parse_math(text, letters)
    except MathParseError:
        return None
    unknown_letters = {s.name for s in expr.free_symbols} - letters - {"C", "c", "K"}
    if unknown_letters:
        return None
    return expr


def _numbers_equal(a: sp.Expr, b: sp.Expr, approximate: bool, b_text: str) -> bool | None:
    decimals = None
    m = re.findall(r"\d\.(\d+)", b_text)
    if approximate or m:
        decimals = len(m[-1]) if m else 2
    ok = values_match(a, b, decimals)
    if ok is False and decimals is not None:
        # A decimal claim within 0.1% is an approximation, not an error (504.67 / 50.82 = 9.934).
        va, vb = to_complex(a), to_complex(b)
        if va is not None and vb is not None and abs(va - vb) <= 1e-3 * abs(va):
            return True
    return ok


# ---------------------------------------------------------------------------
# Any problem: numeric claims only
# ---------------------------------------------------------------------------
# For questions the verifiers do not understand, the only claims checked are purely numeric ones
# ("12 x 5 = 50"): they are true or false whatever the problem is about. The guards below keep prose
# from being read as a numeric claim, each one learned from a false alarm on real model output:
#   - one side must contain an operation: "6 = 45" is usually a truncated "g ∇ 6 = 45";
#   - the relation must start a clause: "3 times 4 + 2 = 14" must not become "4 + 2 = 14";
#   - the claim must end there: "= 50%" or "= 3!" are not the number written;
#   - modular and rounding contexts are skipped: "17 ÷ 5 = 3 remainder 2", "units digit ... = 8";
#   - an integer next to the true value is a rounding, not an error: "1000 / 3 = 333 boxes".

_MODULAR_CONTEXT = re.compile(
    r"remainder|\bmod(?:ulo)?\b|≡|congruen|\b(?:units?|last|ones|tens)\s+digits?|\bbase\b|divisib|\bfloor\b|\bceil"
    r"|⌊|⌈|\bround(?:ed|ing)?\b(?!\s+table)|nearest|integer\s+part|percent|%",
    re.I,
)
_OPERATOR_WORDS = {
    "times", "plus", "minus", "divided", "by", "over", "of", "and", "multiplied", "squared", "cubed", "power",
    "root", "than", "to", "mod", "modulo", "choose", "nabla", "star", "circ", "oplus", "otimes", "diamond", "ast",
    "bullet", "dagger", "op", "with", "from", "at",
}
_HAS_OPERATION = re.compile(r"(?<=[\w).°])\s*[-+*/^]|[a-z]{2,}\s*\(")
# What follows the relation continues it: "= 50%", "= 3!", "= 2 * 5 sin(t)", "= 1/2 + ... \\ + 1/42".
_TRUNCATED_RIGHT = re.compile(r"^\s*(?:\\\\\s*)?(?:[%!^°'(\d+\-*/]|\.\d|[^\x00-\x7f]|(?:sin|cos|tan|log|lg|ln|sqrt|exp|pi)\b|[A-Za-z]\b)")
_NUMERIC_NAMES = re.compile(r"\b(?:sqrt|sin|cos|tan|log|lg|ln|exp|pi|e|abs|factorial|binomial|gcd|lcm|floor|ceiling|ceil)\b")
# "4sqrt(3) / 6sqrt(3)": does the implicit product bind tighter than "/"? Ambiguous, so not checked.
_AMBIGUOUS_DIVISION = re.compile(r"/\s*\d+(?:\.\d+)?\s*[A-Za-z(]")
# Hypotheses and tests: "we get 0 + 14 * 71 = 999 ... Since 994 is less than 999".
_HYPOTHETICAL = re.compile(r"\b(?:suppose|assum\w*|if\s+we|whether|would|try\w*|guess\w*|hypothes\w*|less\s+than|greater\s+than)\b", re.I)


def _clause_bounds_ok(step_text: str, span: str) -> bool:
    pos = step_text.find(span)
    if pos < 0:
        return False
    before = step_text[:pos].rstrip()
    if before and before[-1] not in ":;,.(=":
        word = re.search(r"([A-Za-z]+)$", before)
        if not word or len(word.group(1)) < 2 or word.group(1).lower() in _OPERATOR_WORDS:
            return False
    return not _TRUNCATED_RIGHT.match(step_text[pos + len(span) :])


def _numeric_value(text: str) -> sp.Expr | None:
    t = text.strip()
    # A side that starts with a binary operator, or a list bullet ("- 48 - 2"), was cut from a longer expression.
    if not t or t[0] in "+*/^" or re.match(r"-\s", t):
        return None
    # Letters that are not numeric functions mean unknowns, even when they cancel (f(6)/f(3), 0*x).
    if re.search(r"[A-Za-z]", _NUMERIC_NAMES.sub("", t)) or _AMBIGUOUS_DIVISION.search(t):
        return None
    try:
        expr = parse_math(t)
    except MathParseError:
        return None
    return None if expr.free_symbols else expr


_TRIG_NAME = re.compile(r"(?<![A-Za-z])(?:sin|cos|tan|sec|csc|cot)(?![A-Za-z])")
_TRIG_FUNCS = (sp.sin, sp.cos, sp.tan, sp.sec, sp.csc, sp.cot)


def degree_readings(text: str, value: sp.Expr | None) -> list[sp.Expr]:
    """Other readings of a numeric side that involves degrees. "150 - 30 = 120°" uses the degree sign as a
    unit label, and "sin 30 = 1/2" means the sine of 30 degrees. A claim is an error only if it is false
    under every reading, so a convention never produces an alarm."""
    out: list[sp.Expr] = []
    if "°" in text:
        plain = _numeric_value(text.replace("°", ""))
        if plain is not None:
            out.append(plain)
    if value is not None and _TRIG_NAME.search(text):
        try:
            deg = value.replace(
                lambda e: isinstance(e, _TRIG_FUNCS) and e.args[0].is_number and not e.args[0].has(sp.pi),
                lambda e: e.func(e.args[0] * sp.pi / 180),
            )
        except (TypeError, ValueError):
            deg = value
        if deg != value:
            out.append(deg)
    return out


def _true_under_some_reading(a: sp.Expr, b: sp.Expr, a_text: str, b_text: str, check) -> bool:
    if not ("°" in a_text + b_text or _TRIG_NAME.search(a_text + b_text)):
        return False
    return any(
        check(x, y) for x in [a, *degree_readings(a_text, a)] for y in [b, *degree_readings(b_text, b)] if (x, y) != (a, b)
    )


# Whole-count language: "2250 / 360 = 6 full rotations", "250 / 40 = 6 batches at most". There an integer
# equal to the floor or ceiling of the quotient is integer division, not an error.
_WHOLE_COUNT = re.compile(
    r"\b(?:full|whole|complete|remain\w*|left\s*over|leftover|at\s+most|at\s+least|maximum|minimum|quotient"
    r"|can\s+(?:make|fill|buy|afford|fit|get)|whole\s+number)\b",
    re.I,
)


def _numeric_claim(a: sp.Expr, b: sp.Expr, b_text: str, approximate: bool, whole_count: bool = True) -> bool | None:
    va, vb = to_complex(a), to_complex(b)
    if va is None or vb is None or abs(va.imag) > 1e-9 or abs(vb.imag) > 1e-9:
        return None
    va, vb = va.real, vb.real
    if abs(va - vb) <= 1e-9 * max(1.0, abs(va)):
        return True
    decimals = re.findall(r"\d\.(\d+)", b_text)
    if approximate or decimals:
        places = len(decimals[-1]) if decimals else 2
        return abs(va - vb) <= max(0.51 * 10 ** (-places), 1e-3 * abs(va))
    if whole_count and float(vb).is_integer() and not float(va).is_integer() and vb in (float(sp.floor(va)), float(sp.ceiling(va))):
        return None
    return False


def _display_value(a: sp.Expr, degrees: bool = False) -> str:
    """The true value of a side; in degrees when the claim was written in degrees (-pi/6 -> -30°)."""
    if degrees:
        d = sp.nsimplify(sp.simplify(a * 180 / sp.pi))
        if not d.has(sp.pi):
            return f"{_display_value(d)}°"
    r = sp.nsimplify(a)
    if isinstance(r, sp.Rational) and r.q > 1000:
        return f"{float(a):.6g}"
    return pretty(r)


def verify_arithmetic(answer: str, question: str) -> StepReport:
    """Check only the purely numeric claims of an answer (for problems no verifier understands)."""
    chains = extract_chains(answer)
    checks: list[Check] = []
    verified: set[int] = set()
    failed: set[int] = set()
    n_checked = 0
    if _MODULAR_CONTEXT.search(question):
        return StepReport(checks, verified, failed, len(chains), 0)
    step_texts = split_steps(normalize_text(answer))
    for chain in chains:
        # Guards apply to the sentence the relation is in; on ProcessBench dev, paragraph-wide guards
        # removed true detections without removing any additional false alarm.
        step_text = step_texts[chain.step] if chain.step < len(step_texts) else ""
        if (
            _MODULAR_CONTEXT.search(step_text)
            or _STATED_FALSE.search(step_text)
            or _SUBSTITUTION.search(step_text)
            or _HYPOTHETICAL.search(step_text)
            or not _clause_bounds_ok(step_text, chain.text)
        ):
            continue
        values = [_numeric_value(t) for t in chain.sides]
        for i in range(len(values) - 1):
            a, b = values[i], values[i + 1]
            if a is None or b is None:
                continue
            if not (_HAS_OPERATION.search(chain.sides[i].strip()) or _HAS_OPERATION.search(chain.sides[i + 1].strip())):
                continue
            n_checked += 1
            approx = chain.approximate[i] if i < len(chain.approximate) else False
            whole = bool(_WHOLE_COUNT.search(step_text))
            ok = _numeric_claim(a, b, chain.sides[i + 1], approx, whole_count=whole)
            if ok is False and _true_under_some_reading(
                a, b, chain.sides[i], chain.sides[i + 1],
                lambda x, y, text=chain.sides[i + 1], approx=approx, whole=whole: _numeric_claim(x, y, text, approx, whole_count=whole),
            ):
                ok = True
            if ok is False:
                expected = _display_value(a, degrees="°" in chain.sides[i + 1])
                failed.add(chain.step)
                checks.append(
                    Check("arithmetic", FAIL, f"Arithmetic error: {chain.sides[i]} = {expected}, not {chain.sides[i + 1]}.", step=chain.step, expected=expected, observed=chain.sides[i + 1])
                )
                break  # the rest of this chain builds on the wrong value
            if ok:
                verified.add(chain.step)
    return StepReport(checks, verified - failed, failed, len(chains), n_checked)


# ---------------------------------------------------------------------------
# Value problems: relations that must hold
# ---------------------------------------------------------------------------
# A value problem's steps mix the question's conditions with derived quantities ("x = 5", "2x - 1 = 9",
# "the sum is 7"), so steps are not tracked as transformations of one equation. Two claims are checked:
#   - given polynomial equations, every relation among the unknowns must hold at one of their solutions
#     (complex ones included): "x = 4" when the roots are 2 and 3 is an error wherever it appears;
#   - a rewrite of the expression being optimised must equal it ("x^2 - 6x + 11 = (x - 3)^2 + 2").
# Steps that are hypothetical, substituted into, or rejected are skipped, as in the arithmetic check, and
# so are relations of indexed unknowns ("x_1 + x_2 = 5"), which name roots rather than the unknown.

_INDEXED = re.compile(r"[A-Za-z]\s*_|\b[A-Za-z]\d|[α-ω]")
_INEQUALITY = re.compile(r"[<>≤≥≠]")


def _merge(a: StepReport, b: StepReport) -> StepReport:
    return StepReport(a.checks + b.checks, (a.verified_steps | b.verified_steps) - a.failed_steps - b.failed_steps,
                      a.failed_steps | b.failed_steps, a.n_relations, a.n_checked + b.n_checked)


def _holds_at_a_root(relation: sp.Expr, unknowns: tuple[sp.Symbol, ...], equations) -> bool | None:
    """Does ``relation = 0`` hold at some solution of the equations? None: cannot tell."""
    try:
        return _holds_at_a_root_unguarded(relation, unknowns, equations)
    except Exception:  # SymPy raises many types on unusual input; any of them means "cannot tell"
        return None


def _holds_at_a_root_unguarded(relation: sp.Expr, unknowns: tuple[sp.Symbol, ...], equations) -> bool | None:
    if len(unknowns) == 1:
        var = unknowns[0]
        try:
            num = sp.together(relation).as_numer_denom()[0]
            polys = [sp.together(lhs - rhs).as_numer_denom()[0] for lhs, rhs in equations]
            if not all(p.is_polynomial(var) for p in [num, *polys]):
                return None
            common = sp.Poly(polys[0], var)
            for p in polys[1:]:
                common = sp.gcd(common, sp.Poly(p, var))
            if common.degree() < 1:
                return None  # the equations have no common root: nothing to compare with
            if sp.expand(num) == 0:
                return True
            return sp.gcd(common, sp.Poly(num, var)).degree() >= 1
        except (sp.PolynomialError, sp.SympifyError, TypeError, ValueError):
            return None
    if not all(sp.Poly(lhs - rhs, *unknowns).is_linear for lhs, rhs in equations):
        return None
    lin = sp.linear_eq_to_matrix([lhs - rhs for lhs, rhs in equations], list(unknowns))
    sols = sp.linsolve(lin, list(unknowns))
    if not isinstance(sols, sp.FiniteSet) or len(sols) != 1:
        return None
    point = dict(zip(unknowns, next(iter(sols)), strict=True))
    if any(v.free_symbols for v in point.values()):
        return None
    residual = to_complex(sp.simplify(relation.subs(point)))
    return None if residual is None else abs(residual) < 1e-9


def verify_value_steps(problem: Problem, answer: str) -> StepReport:
    chains = extract_chains(answer)
    step_texts = split_steps(normalize_text(answer))
    checks: list[Check] = []
    verified: set[int] = set()
    failed: set[int] = set()
    n_checked = 0
    unknowns: tuple[sp.Symbol, ...] = ()
    if problem.equations:
        unknowns = tuple(sorted(set().union(*((lhs - rhs).free_symbols for lhs, rhs in problem.equations)), key=lambda s: s.name))
    target_var = next(iter(problem.target.free_symbols)) if problem.target is not None and len(problem.target.free_symbols) == 1 else None
    if not unknowns and (problem.equations or target_var is None):
        return StepReport(checks, verified, failed, len(chains), 0)
    names = tuple(unknowns) or (target_var,)
    side_problem = Problem("system", variables=names)
    eq_text = ", ".join(f"{pretty(lhs)} = {pretty(rhs)}" for lhs, rhs in problem.equations)

    for chain in chains:
        step_text = step_texts[chain.step] if chain.step < len(step_texts) else ""
        if (_STATED_FALSE.search(step_text) or _SUBSTITUTION.search(step_text) or _HYPOTHETICAL.search(step_text)
                or _INDEXED.search(chain.text)):
            continue
        texts = []
        for t in chain.sides:
            cut = _INEQUALITY.search(t)
            texts.append(t[: cut.start()] if cut else t)
            if cut:
                break  # "(x - 3)^2 + 2 >= 2": the chain of equalities ends here
        exprs = [_parse_side(t, side_problem, allow_bare=True) for t in texts]
        if any(e is not None and not e.free_symbols <= set(names) for e in exprs):
            continue  # "c = -72": a coefficient of the quadratic formula, not the unknown
        if unknowns:
            with_var = [i for i, e in enumerate(exprs) if e is not None and e.free_symbols]
            if not with_var or exprs[-1] is None:
                continue
            first, last = with_var[0], len(exprs) - 1
            if first == last:  # "9 = 2x - 1"
                first = 0
                if first == last or exprs[0] is None:
                    continue
            relation = exprs[first] - exprs[last]
            ok = _holds_at_a_root(relation, unknowns, problem.equations)
            if ok is None:
                continue
            n_checked += 1
            if ok:
                verified.add(chain.step)
            else:
                failed.add(chain.step)
                checks.append(Check("step", FAIL, f"{texts[first].strip()} = {texts[last].strip()} does not hold for any solution of {eq_text}.",
                                    step=chain.step, expected=None, observed=chain.text))
            continue
        # The expression being optimised, rewritten: every rewrite must equal it.
        start = next((i for i, e in enumerate(exprs) if e is not None and exprs_equivalent(e, problem.target, real_only=True)), None)
        if start is None:
            continue
        for i in range(start, len(exprs) - 1):
            a, b = exprs[i], exprs[i + 1]
            if a is None or b is None or not a.free_symbols or not b.free_symbols:
                break
            n_checked += 1
            if exprs_equivalent(a, b, real_only=True) is False:
                failed.add(chain.step)
                checks.append(Check("step", FAIL, f"Invalid rewrite: {texts[i].strip()} is not equal to {texts[i + 1].strip()}.",
                                    step=chain.step, expected=texts[i].strip(), observed=texts[i + 1].strip()))
                break
            verified.add(chain.step)
    return StepReport(checks, verified - failed, failed, len(chains), n_checked)


# Relations written down in order to be rejected, and steps that substitute into rather than transform.
_STATED_FALSE = re.compile(
    r"\((?:false|incorrect|not\s+true|invalid)\)|\b(?:false|contradiction|impossible|extraneous|not\s+(?:a\s+)?(?:valid|true)|"
    r"does\s*n[o']t\s+(?:satisfy|work|hold|equal|equate)|is\s*n[o']t\s+(?:a\s+solution|equal|true|correct)|not\s+correct|reject|discard)\b|≠|✗|❌",
    re.I,
)
_SUBSTITUTION = re.compile(r"\b(?:substitut\w*|plug\w*|check\w*|verif\w*|test\w*)\b", re.I)


def verify_steps(problem: Problem, answer: str) -> StepReport:
    if problem.kind in ("unknown", "word"):
        return verify_arithmetic(answer, problem.raw)
    if problem.kind == "trig" or (problem.kind == "value" and problem.relations):
        from backend.app.symbolic.trig import TrigAbstain
        from backend.app.verifiers.inequality import verify_inequality_steps
        from backend.app.verifiers.trig import verify_trig_steps

        try:
            if problem.kind == "trig":
                return verify_trig_steps(problem, answer)
            return verify_inequality_steps(problem, answer, integer=True)  # an integer condition on an inequality
        except (TrigAbstain, sp.PolynomialError, ValueError, TypeError, NotImplementedError, ZeroDivisionError, RecursionError):
            return verify_arithmetic(answer, problem.raw)
    if problem.kind == "identity":
        from backend.app.verifiers.identity import verify_identity_steps

        try:
            return _merge(verify_identity_steps(problem, answer), verify_arithmetic(answer, problem.raw))
        except (MathParseError, ValueError, TypeError, ZeroDivisionError, NotImplementedError, RecursionError):
            return verify_arithmetic(answer, problem.raw)
    if problem.kind == "matrix":
        from backend.app.verifiers.matrix import verify_matrix_steps

        try:
            return verify_matrix_steps(problem, answer)
        except (MathParseError, ValueError, TypeError, ZeroDivisionError, NotImplementedError, RecursionError,
                AttributeError, sp.MatrixError):
            return verify_arithmetic(answer, problem.raw)
    if problem.kind == "value" and isinstance(problem.payload, BaseTask):
        return StepReport([], set(), set(), len(extract_chains(answer)), 0)  # "2026 = 5623" is right here
    if problem.kind == "value":
        return _merge(verify_arithmetic(answer, problem.raw), verify_value_steps(problem, answer))
    if problem.kind == "inequality":
        from backend.app.verifiers.inequality import verify_inequality_steps

        return verify_inequality_steps(problem, answer)
    chains = extract_chains(answer)
    normalized = normalize_text(answer)
    step_texts = split_steps(normalized)
    paragraphs = step_paragraphs(normalized)
    checks: list[Check] = []
    verified: set[int] = set()
    failed: set[int] = set()
    n_checked = 0
    var = problem.variable
    letters = _letters(problem)
    equation_mode = problem.kind == "equation" and var is not None
    system_truth = None
    if problem.kind == "system":
        system_truth = solve_system(list(problem.equations), list(problem.variables))

    # (solution set, step, text) for equation-transformation tracking
    equations: list[tuple[SolutionSet, int, str]] = []
    if equation_mode:
        lhs, rhs = problem.equations[0]
        equations.append((solve_equation(lhs, rhs, var), -1, f"{pretty(lhs)} = {pretty(rhs)}"))

    def fail(name: str, message: str, step: int, expected=None, observed=None) -> None:
        failed.add(step)
        checks.append(Check(name, FAIL, message, step=step, expected=expected, observed=observed))

    def holds(sides: list[_Side], chain: Chain, i: int) -> None:
        """Check sides[i] == sides[i+1] as an identity."""
        nonlocal n_checked
        a, b = sides[i], sides[i + 1]
        if (a.integrand is not None) != (b.integrand is not None):
            integral, other = (a, b) if a.integrand is not None else (b, a)
            if other.expr is None:
                return
            n_checked += 1
            try:
                ok = exprs_equivalent(sp.diff(other.expr, integral.int_var), integral.integrand, real_only=True)
            except Exception:
                ok = None
            if ok is False:
                fail("step", f"Invalid antiderivative: differentiating {other.text} does not give back {pretty(integral.integrand)}.", chain.step, None, other.text)
            elif ok:
                verified.add(chain.step)
            return
        if a.expr is None or b.expr is None:
            return
        n_checked += 1
        approx = chain.approximate[i] if i < len(chain.approximate) else False
        if not a.expr.free_symbols and not b.expr.free_symbols:
            ok = _numbers_equal(a.expr, b.expr, approx, b.text)
            if ok is False and _true_under_some_reading(a.expr, b.expr, a.text, b.text, lambda x, y: _numbers_equal(x, y, approx, b.text)):
                ok = True
            if ok is False:
                shown = _display_value(a.expr, degrees="°" in b.text)
                fail("arithmetic", f"Arithmetic error: {a.text} = {shown}, not {b.text}.", chain.step, shown, b.text)
            elif ok:
                verified.add(chain.step)
            return
        if problem.kind == "limit" and problem.point is not None and (bool(a.expr.free_symbols) != bool(b.expr.free_symbols)):
            # "x + 1 = 2": evaluating at the limit point.
            with_var, without = (a, b) if a.expr.free_symbols else (b, a)
            try:
                val = sp.limit(with_var.expr, problem.variable, problem.point)
            except Exception:
                return
            ok = values_match(without.expr, val)
            if ok is False:
                fail("step", f"Substituting {problem.variable} -> {pretty(problem.point)} into {with_var.text} gives {pretty(val)}, not {without.text}.", chain.step, pretty(val), without.text)
            elif ok:
                verified.add(chain.step)
            return
        ok = exprs_equivalent(a.expr, b.expr, real_only=True)
        if ok is False:
            fail("step", f"Invalid rewrite: {a.text} is not equal to {b.text}.", chain.step, a.text, b.text)
        elif ok:
            verified.add(chain.step)

    pending_or: list[tuple[SolutionSet, int, str]] = []
    valid_anchor: SolutionSet | None = equations[0][0] if equations else None

    for chain in chains:
        step_text = step_texts[chain.step] if chain.step < len(step_texts) else ""
        if _STATED_FALSE.search(paragraphs[chain.step] if chain.step < len(paragraphs) else step_text):
            continue  # "2 + 1 = 1 (False)": written down to be rejected, not claimed
        operator_chain = any(_DERIV_OP.search(t) or t.lstrip().startswith("∫") for t in chain.sides)
        sides = [_parse_integral_side(t, problem) or _Side(t, _parse_side(t, problem, operator_chain)) for t in chain.sides]
        has_var = [s.expr is not None and bool(s.expr.free_symbols & {sp.Symbol(n) for n in letters}) for s in sides]

        if equation_mode or problem.kind == "system":
            # Identities inside the chain: numeric pairs, and rewrites of the unknown before the last '='.
            for i in range(len(sides) - 1):
                both_numeric = sides[i].expr is not None and sides[i + 1].expr is not None and not has_var[i] and not has_var[i + 1]
                rewrite = has_var[i] and has_var[i + 1] and len(sides) >= 3 and i < len(sides) - 2
                if both_numeric or rewrite:
                    holds(sides, chain, i)
            if _SUBSTITUTION.search(step_text):
                continue  # "substitute x = 6 into the original equation": a check, not a transformation
            first = next((s for s, hv in zip(sides, has_var, strict=True) if hv), None)
            last = sides[-1]
            if first is None or last.expr is None or first is last:
                continue
            if problem.kind == "system":
                if system_truth is None:
                    continue
                residual = to_complex((first.expr - last.expr).subs(system_truth))
                n_checked += 1
                if residual is not None and abs(residual) > 1e-6:
                    fail("step", f"{first.text} = {last.text} is not consistent with the system (it fails at the true solution).", chain.step, None, chain.text)
                else:
                    verified.add(chain.step)
                continue

            current = solve_equation(first.expr, last.expr, var)
            if current.kind == "unknown":
                continue
            if current.kind == "all" and has_var[-1]:
                # "x^2 - 5x + 6 = (x - 2)(x - 3)": a true identity rewrites an expression; it does not
                # transform the equation, so the solution set being tracked is unchanged. (A wrong
                # rewrite is not an identity and is judged as an equation below.)
                n_checked += 1
                verified.add(chain.step)
                continue
            prev_set, _prev_step, prev_text = equations[-1]
            n_checked += 1
            relation = relate_solution_sets(prev_set, current)
            if relation != "equivalent" and any(chain.approximate) and _approx_same(prev_set, current, chain.text):
                relation = "equivalent"  # "x ≈ 0.333" for x = 1/3
            if relation != "equivalent" and valid_anchor is not None and relate_solution_sets(valid_anchor, current) == "equivalent":
                relation = "equivalent"  # recovers from an earlier error ("x = 8 -> x = 6")
            if relation == "lost" and current.kind == "finite":
                # "x = 2 or x = 3", or one case per line ("x - 6 = 0 -> x = 6" then "x - 3 = 0 -> x = 3"):
                # accumulate the cases before judging; a root is lost only if the enumeration ends without it.
                if pending_or and chain.step - pending_or[-1][1] > 1:
                    _flush_lost(pending_or, prev_set, prev_text, var, fail)
                    pending_or = []
                pending_or.append((current, chain.step, chain.text))
                union = _union([p[0] for p in pending_or])
                if relate_solution_sets(prev_set, union) == "equivalent":
                    equations.append((union, chain.step, " or ".join(p[2] for p in pending_or)))
                    verified.update(p[1] for p in pending_or)
                    pending_or = []
                continue
            if pending_or:
                # A disjunction that never completed: the solutions were lost.
                _flush_lost(pending_or, prev_set, prev_text, var, fail)
                pending_or = []
                prev_set, _prev_step, prev_text = equations[-1]
                relation = relate_solution_sets(prev_set, current)
            if relation == "equivalent":
                verified.add(chain.step)
                valid_anchor = current
            elif relation == "gained":
                # Squaring is often announced on the line before the equation it produces.
                context = " ".join(step_texts[max(0, chain.step - 1) : chain.step + 1])
                if re.search(r"squar|multipl", context, re.I):
                    checks.append(Check("step", WARN, f"{chain.text} has more solutions than {prev_text}; extra solutions must be checked.", step=chain.step))
                else:
                    fail(
                        "step",
                        f"Invalid step: {first.text} = {last.text} has solutions ({current.describe(var)}) that do not satisfy {prev_text}.",
                        chain.step,
                        prev_set.describe(var),
                        current.describe(var),
                    )
            elif relation in ("different", "lost"):
                fail(
                    "step",
                    f"Invalid step: {prev_text} does not imply {first.text} = {last.text} "
                    f"(solution changes from {prev_set.describe(var)} to {current.describe(var)}).",
                    chain.step,
                    prev_set.describe(var),
                    current.describe(var),
                )
            equations.append((current, chain.step, f"{first.text} = {last.text}"))
        else:
            for i in range(len(sides) - 1):
                holds(sides, chain, i)

    if pending_or and equations:
        _flush_lost(pending_or, equations[-1][0], equations[-1][2], var, fail)

    # Report only the first failure of each kind in full detail; the UI marks all failed steps.
    return StepReport(checks=checks, verified_steps=verified - failed, failed_steps=failed, n_relations=len(chains), n_checked=n_checked)


def _approx_same(a: SolutionSet, b: SolutionSet, text: str) -> bool:
    if a.kind != "finite" or b.kind != "finite" or len(a.values) != len(b.values):
        return False
    decimals = decimals_in(text)
    return all(values_match(vb, va, decimals) for va, vb in zip(a.values, b.values, strict=True))


LOST_ROOTS = "Solutions were lost after"


def _flush_lost(pending, prev_set, prev_text, var, fail) -> None:
    union = _union([p[0] for p in pending])
    step = pending[0][1]
    fail(
        "step",
        f"{LOST_ROOTS} {prev_text}: expected {prev_set.describe(var)}, got {union.describe(var)}.",
        step,
        prev_set.describe(var),
        union.describe(var),
    )


def _union(sets: list[SolutionSet]) -> SolutionSet:
    values: list[sp.Expr] = []
    for s in sets:
        for v in s.values:
            if not any(exprs_equivalent(v, w) for w in values):
                values.append(v)
    return SolutionSet("finite", tuple(values))
