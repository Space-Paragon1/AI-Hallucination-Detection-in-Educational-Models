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
from backend.app.symbolic.extract import Chain, extract_chains, split_steps
from backend.app.symbolic.normalize import normalize_text
from backend.app.symbolic.parser import MathParseError, parse_math
from backend.app.symbolic.problem import Problem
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
    return values_match(a, b, decimals)


_DISJUNCTION = re.compile(r"=[^=]*\b(?:or|and)\b[^=]*=|=\s*-?[\w.]+\s*,\s*[a-z]\s*=", re.I)


def verify_steps(problem: Problem, answer: str) -> StepReport:
    chains = extract_chains(answer)
    step_texts = split_steps(normalize_text(answer))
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
            if ok is False:
                fail("arithmetic", f"Arithmetic error: {a.text} = {pretty(sp.nsimplify(a.expr))}, not {b.text}.", chain.step, pretty(sp.nsimplify(a.expr)), b.text)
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
            prev_set, _prev_step, prev_text = equations[-1]
            n_checked += 1
            relation = relate_solution_sets(prev_set, current)
            if relation != "equivalent" and any(chain.approximate) and _approx_same(prev_set, current, chain.text):
                relation = "equivalent"  # "x ≈ 0.333" for x = 1/3
            if relation != "equivalent" and valid_anchor is not None and relate_solution_sets(valid_anchor, current) == "equivalent":
                relation = "equivalent"  # recovers from an earlier error ("x = 8 -> x = 6")
            same_step_disjunction = (
                pending_or and pending_or[-1][1] == chain.step
            ) or _DISJUNCTION.search(step_texts[chain.step] if chain.step < len(step_texts) else "")
            if relation == "lost" and current.kind == "finite" and same_step_disjunction:
                # "x = 2 or x = 3": accumulate a disjunction (within one step) before judging.
                if pending_or and pending_or[-1][1] != chain.step:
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
                step_text = step_texts[chain.step] if chain.step < len(step_texts) else ""
                if re.search(r"squar|multipl", step_text, re.I):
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


def _flush_lost(pending, prev_set, prev_text, var, fail) -> None:
    union = _union([p[0] for p in pending])
    step = pending[0][1]
    fail(
        "step",
        f"Solutions were lost after {prev_text}: expected {prev_set.describe(var)}, got {union.describe(var)}.",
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
