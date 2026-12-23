"""Verify trigonometric equations: the final solution set and each solving step.

The final claim is read from the closing lines of the answer: a list of angles ("x = pi/6 or x = 5pi/6",
"x = 30°, 150°") or families with an integer parameter ("x = pi/6 + 2k pi", "x = (-1)^n pi/6 + n pi").
It is judged against the question's own goal:

- an interval: every solution in it must be listed and nothing else;
- the general solution: the families must describe exactly the solution set;
- neither ("Solve sin x = 1/2"): a value that is not a solution is wrong, but a correct list of some
  solutions is not judged, since textbooks differ on what such a question asks for.

A step that solves the equation must keep its solutions: it may narrow them to one case ("x = pi/6") or
widen them (squaring), but not replace them ("sin x = 1/2 -> x = pi/3").
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import sympy as sp

from backend.app.symbolic.equivalence import decimals_in, pretty, tidy_math, to_complex
from backend.app.symbolic.extract import extract_boxed, extract_chains, split_steps
from backend.app.symbolic.normalize import normalize_text
from backend.app.symbolic.parser import MathParseError, parse_math
from backend.app.symbolic.problem import Problem
from backend.app.symbolic.trig import (
    TRIG_FUNCS,
    Periodic,
    TrigAbstain,
    angle_text,
    contains,
    describe_general,
    describe_values,
    family_of,
    in_interval,
    interval_text,
    periodic,
    read_angle,
    same_set,
    scale_arguments,
    solve_periodic,
    subset,
)
from backend.app.verifiers.base import FAIL, INCONCLUSIVE, PASS, Check

_PARAMS = ("k", "n", "m")
# "k ∈ Z", "where k is an integer", "for any integer n", "(n ∈ ℤ)", "k = 0, ±1, ±2, ..."
_INTEGER_NOTE = re.compile(
    r"[,;]?\s*\(?\s*(?:where|for|with)?\s*(?:any|all|some|every|each)?\s*(?:integers?\s+)?(?P<p>[knm])\s*"
    r"(?:in\s*(?:mathbb\s*\{?\s*Z\s*\}?|Z\b|ℤ|the\s+integers)|is\s+(?:an?\s+|any\s+)?integer|=\s*0\s*,\s*±\s*1.*?)\s*\)?",
    re.I,
)
_ANY_INTEGER = re.compile(
    r"[,;]?\s*\(?\s*(?:where|for)\s+(?:any|all|every|each|some)?\s*integers?\s+[knm]\s*\)?"
    r"|[,;]?\s*\(\s*(?:with\s+|where\s+|for\s+)?[knm]\s+(?:an?\s+|any\s+)?integers?\s*\)"
    r"|[,;]\s*(?:with\s+|where\s+|for\s+)?[knm]\s+(?:an?\s+|any\s+)integers?\b",
    re.I,
)
_LEFTOVER_MATH = re.compile(r"[-+(]*(?:\d+(?:\.\d+)?|\d*[knm]?pi)(?:/\d+)?[°)]*[,.]?|.*=.*")
_NO_SOLUTION = re.compile(r"\bno\s+(?:real\s+)?(?:solutions?|values?|angles?)\b|\bempty\s+set\b|∅|\bnone\b", re.I)
_CONCLUSION = re.compile(
    r"\b(?:so|therefore|thus|hence|(?:this|which)\s+gives|the\s+solutions?\s+(?:set\s+)?(?:is|are)|the\s+answers?\s+(?:is|are)|"
    r"final\s+answer|answer\s*:)",
    re.I,
)
# Lines that are not claims about the solutions: checks, rejections, hypotheses, reference angles.
_NOT_A_CLAIM = re.compile(
    r"\b(?:check\w*|verif\w*|substitut\w*|plug\w*|test\w*|reject\w*|discard\w*|extraneous|not\s+(?:a\s+)?(?:valid|solution)|"
    r"excluded|impossible|outside|not\s+in|reference\s+angle)\b|^\s*(?:if|suppose|assume)\b|≠|✗|❌",
    re.I,
)
# Steps are also skipped where they state there is no solution ("sin x = 2 has no solution") or a hypothesis.
_SKIP_STEP = re.compile(_NOT_A_CLAIM.pattern + r"|\bno\s+(?:real\s+)?solutions?\b|\b(?:if|suppose|assume)\b", re.I)


def _math_prefix(chunk: str) -> str:
    """The list of angles at the start of ``chunk``, without the prose after it ("... 5π/6 I'm sure")."""
    from backend.app.symbolic.extract import is_mathy

    tokens = chunk.split()
    kept = []
    for token in tokens:
        bare = token.strip(",")
        if re.fullmatch(r"[±∓,()]+", token) or bare.lower() in ("or", "and") or is_mathy(bare):
            kept.append(token)
        else:
            break
    rest = tokens[len(kept) :]
    if any(_LEFTOVER_MATH.fullmatch(t) for t in rest):
        return chunk  # more math after the prose: not a plain list, so leave it unreadable
    while kept and kept[-1] in ("I", "A", "or", "and"):
        kept.pop()
    return " ".join(kept)
_FUNCTION_BEFORE = re.compile(r"(?:sin|cos|tan|sec|csc|cot|arcsin|arccos|arctan|ln|log|lg|sqrt|exp|abs)\s*\(?\s*$|[\w)^*/+\-=]\s*$")


def _param(p: str) -> re.Pattern:
    """The integer parameter as a factor: "2k pi", "2kpi", "2pik", "k(pi)" all contain k."""
    return re.compile(rf"(?:(?<![A-Za-z])|(?<=pi)){p}(?:(?![A-Za-z])|(?=pi))")


def _assignments(text: str, var: str) -> list[re.Match]:
    """"x = ..." where x starts a clause: not the x of "sin x = 1/2" or "2x = pi/3"."""
    out = []
    for m in re.finditer(rf"(?<![A-Za-z]){re.escape(var)}\s*(?:=|≈|in\s*\{{)\s*", text):
        before = text[: m.start()]
        word = re.search(r"([A-Za-z]+)\s*$", before)
        if word and word.group(1).lower() not in ("sin", "cos", "tan", "sec", "csc", "cot", "arcsin", "arccos", "arctan"):
            out.append(m)  # prose before: "so x = ..."
        elif not _FUNCTION_BEFORE.search(before):
            out.append(m)
    return out


@dataclass
class Claim:
    values: list[sp.Expr]  # single angles
    families: list[tuple[tuple[sp.Expr, ...], sp.Expr]]  # (bases, period)
    text: str
    decimals: int | None
    none: bool = False


def _split_items(text: str) -> list[str]:
    """Top-level pieces of a list: commas, "or", "and" outside brackets."""
    items, depth, cur = [], 0, ""
    tokens = re.split(r"(\(|\)|,|\bor\b|\band\b)", text)
    for tok in tokens:
        if tok == "(":
            depth += 1
        elif tok == ")":
            depth -= 1
        if depth == 0 and tok in (",", "or", "and"):
            items.append(cur)
            cur = ""
        else:
            cur += tok
    items.append(cur)
    return [i.strip() for i in items if i.strip()]


def _expand_pm(text: str) -> list[str]:
    for sym, pair in (("±", ("+", "-")), ("∓", ("-", "+")), ("+-", ("+", "-"))):
        if sym in text:
            head, tail = text.split(sym, 1)
            return [t for op in pair for t in _expand_pm(f"{head}{op}{tail}")]
    return [text]


def _read_item(text: str, problem: Problem, claim: Claim) -> bool:
    """Add one listed angle or family to ``claim``; False if it cannot be read."""
    var = problem.variable.name
    text = re.sub(r"\s*\(?\s*(?:rad(?:ians?)?)\s*\)?\s*$", "", text.strip().rstrip(".;:"), flags=re.I)
    if not text:
        return True
    params = [p for p in _PARAMS if _param(p).search(text) and p != var]
    if len(params) > 1:
        return False
    for piece in _expand_pm(text):
        try:
            value = read_angle(piece, problem.unit, frozenset(params))
        except (MathParseError, TrigAbstain):
            return False
        if params:
            k = sp.Symbol(params[0])
            if value.free_symbols != {k}:
                return False
            fam = family_of(value, k)
            if fam is None:
                return False
            claim.families.append(fam)
        else:
            if value.free_symbols or to_complex(value) is None:
                return False
            claim.values.append(value)
    return True


def parse_claim(region: str, problem: Problem) -> Claim | None:
    """The angles or families claimed in ``region`` (normalized text)."""
    var = re.escape(problem.variable.name)
    text = _ANY_INTEGER.sub(" ", _INTEGER_NOTE.sub(" ", region))
    if _NO_SOLUTION.search(text) and not re.search(rf"(?<![A-Za-z]){var}\s*=", text):
        return Claim([], [], "no solution", None, none=True)
    claim = Claim([], [], "", None)
    assigns = _assignments(text, problem.variable.name)
    if assigns:
        chunks = []
        for i, m in enumerate(assigns):
            end = assigns[i + 1].start() if i + 1 < len(assigns) else len(text)
            chunk = text[m.end() : end]
            chunk = re.split(r"[.;](?:\s|$)|\n|->|=>|\b(?:so|which|since|because|where|in\s+the\s+interval|on\s+the\s+interval)\b", chunk)[0]
            chunk = _math_prefix(chunk)
            chunk = chunk.rstrip(" }").strip()
            chunk = re.sub(r"\s*\b(?:or|and)\s*$", "", chunk)
            # "x = pi - pi/6 = 5pi/6": the last side is the value
            chunk = re.split(r"(?<![<>!])=(?!=)|≈", chunk)[-1]
            chunks.append(chunk)
    else:
        m = re.search(r"\b(?:solutions?|answers?|angles?|values?)\s+(?:\w+\s+){0,6}?(?:is|are)\s*:?\s*(?P<rest>.+)$", text, re.I)
        if not m:
            return None
        chunks = [_math_prefix(re.split(r"[.;](?:\s|$)|\n|->|=>", m.group("rest"))[0])]
    for chunk in chunks:
        for item in _split_items(chunk):
            if not _read_item(item, problem, claim):
                return None
    if not claim.values and not claim.families:
        return None
    claim.text = tidy_math(" or ".join(c.strip() for c in chunks))
    claim.decimals = decimals_in(claim.text)
    return claim


def _assignment_step(step: str, var: str) -> bool:
    return bool(_assignments(step, var)) or bool(re.search(r"\b(?:solutions?|answers?)\s+(?:\w+\s+){0,6}?(?:is|are)\b", step, re.I))


def claim_region(answer: str, problem: Problem) -> tuple[list[str], str] | None:
    """The final claim, one piece per line: the boxed answer, or the closing run of lines that assign the
    unknown (one family per line is common), starting at the last conclusion word."""
    boxed = extract_boxed(answer)
    if boxed:
        return [normalize_text(boxed)], "boxed"
    var = problem.variable.name
    picked: list[str] = []
    for step in reversed(split_steps(normalize_text(answer))):
        claims = _assignment_step(step, var) or _NO_SOLUTION.search(step)
        if not claims or (_NOT_A_CLAIM.search(step) and not _CONCLUSION.search(step)):
            if picked:
                break
            continue
        marks = list(_CONCLUSION.finditer(step))
        if marks:
            tail = step[marks[-1].end() :]
            picked.insert(0, tail if _assignment_step(tail, var) or _NO_SOLUTION.search(tail) else step)
            break
        picked.insert(0, step)
    return (picked, "last_claim") if picked else None


def read_claim(lines: list[str], problem: Problem) -> Claim | None:
    """The claim of the closing lines. Lines of one kind are read together ("x = pi/6 + 2k pi" then
    "x = 5pi/6 + 2k pi"); when the general solution is followed by the angles in an interval, the last
    kind wins."""
    parsed = [parse_claim(line, problem) for line in lines]
    if any(c is None for c in parsed):
        whole = parse_claim(" or ".join(lines), problem)
        return whole if whole is not None else parsed[-1]
    kinds = ["none" if c.none else "families" if c.families and not c.values else "values" if not c.families else "mixed" for c in parsed]
    keep = len(parsed) - 1
    while keep > 0 and kinds[keep - 1] == kinds[-1]:
        keep -= 1
    if keep == len(parsed) - 1:
        return parsed[-1]
    return parse_claim(" or ".join(lines[keep:]), problem)


# ---------------------------------------------------------------------------
# Final answer
# ---------------------------------------------------------------------------


def _residual(problem: Problem, value: sp.Expr) -> str:
    var = problem.variable
    lhs, rhs = problem.equations[0]
    try:
        lv, rv = sp.nsimplify(sp.simplify(lhs.subs(var, value))), sp.nsimplify(sp.simplify(rhs.subs(var, value)))
        return f"{var} = {angle_text(value, problem.unit)} does not satisfy the equation: the left side is {pretty(lv)}, the right side {pretty(rv)}."
    except Exception:
        return f"{var} = {angle_text(value, problem.unit)} does not satisfy the equation."


def _tol(decimals: int | None) -> float:
    return 1e-9 if decimals is None else 0.6 * 10 ** (-decimals)


def _matches(a: sp.Expr, b: sp.Expr, decimals: int | None) -> bool:
    ca, cb = to_complex(a), to_complex(b)
    return ca is not None and cb is not None and abs(ca - cb) <= _tol(decimals) * max(1.0, abs(cb)) + _tol(decimals)


def _result(status: str, message: str, correction: str | None, claimed: str | None, source: str | None):
    from backend.app.verifiers.final_answer import FinalResult

    return FinalResult(Check("final_answer", status, message, expected=correction, observed=claimed), correction=correction, claimed=claimed, source=source)


def _where(problem: Problem) -> str:
    return interval_text(problem.interval, problem.variable.name, problem.unit) if problem.interval is not None else ""


def verify_trig_final(problem: Problem, answer: str):
    var, unit = problem.variable, problem.unit
    lhs, rhs = problem.equations[0]
    truth = solve_periodic(lhs - rhs, var, unit)
    if truth is None:
        return _result(INCONCLUSIVE, "Could not solve the equation to verify this claim.", None, None, None)
    listed = in_interval(truth, problem.interval) if problem.interval is not None else None
    general = describe_general(truth, var.name, unit)
    correction = describe_values(listed, var.name, unit) if listed is not None else general
    found = claim_region(answer, problem)
    if found is None:
        return _result(INCONCLUSIVE, f"Could not find the solutions claimed for {var}.", correction, None, None)
    lines, source = found
    claim = read_claim(lines, problem)
    if claim is None:
        return _result(INCONCLUSIVE, f"Could not read the solutions claimed for {var}.", correction, None, source)
    tol = _tol(claim.decimals)
    if claim.none:
        empty = truth.empty if listed is None else not listed
        msg = "Verified: the equation has no solution." if empty else f"The answer claims there is no solution, but {correction}."
        return _result(PASS if empty else FAIL, msg, correction, "no solution", source)

    if claim.families:
        try:
            claimed_set = periodic(claim.families)
        except TrigAbstain:
            return _result(INCONCLUSIVE, "Could not compare the claimed families of solutions.", correction, claim.text, source)
        if claim.values:
            return _result(INCONCLUSIVE, "The answer mixes single angles and families of solutions.", correction, claim.text, source)
        if same_set(claimed_set, truth, tol):
            if listed is not None:
                return _result(INCONCLUSIVE, f"The general solution is right, but the answer does not list the solutions in {_where(problem)} ({correction}).", correction, claim.text, source)
            return _result(PASS, f"Verified: the general solution is {general}.", correction, claim.text, source)
        extra = [r for r in claimed_set.residues if not contains(truth, r, tol)]
        missing = [r for r in truth.residues if not contains(claimed_set, r, tol)]
        parts = []
        if extra:
            parts.append(f"includes {var} = {angle_text(extra[0], unit)}, which is not a solution")
        if missing:
            parts.append(f"misses {var} = {angle_text(missing[0], unit)}")
        msg = f"The general solution is {general}; the answer's {claim.text} " + " and ".join(parts) + "."
        return _result(FAIL, msg, correction, claim.text, source)

    # A list of angles.
    wrong = [v for v in claim.values if not contains(truth, v, tol)]
    if wrong:
        msg = _residual(problem, wrong[0])
        if unit == "rad" and all(not re.search(r"pi|°", t) for t in _split_items(claim.text)):
            as_degrees = [v * sp.pi / 180 for v in claim.values]
            if all(contains(truth, v, tol) for v in as_degrees):
                msg = f"The answer gives the angles in degrees ({claim.text}) for an equation in radians: the solutions are {correction}."
        return _result(FAIL, msg + ("" if "solutions are" in msg else f" The solution is {correction}."), correction, claim.text, source)
    if listed is None:
        if problem.goal == "general":
            return _result(FAIL, f"Incomplete: the answer lists particular solutions, but the general solution is {general}.", correction, claim.text, source)
        return _result(INCONCLUSIVE, f"The values given are solutions, but the equation has infinitely many: {general}.", correction, claim.text, source)
    outside = [v for v in claim.values if not any(_matches(v, t, claim.decimals) for t in listed)]
    if outside:
        msg = f"{var} = {angle_text(outside[0], unit)} solves the equation but lies outside {_where(problem)}. The solutions there are {correction}."
        return _result(FAIL, msg, correction, claim.text, source)
    missing = [t for t in listed if not any(_matches(v, t, claim.decimals) for v in claim.values)]
    if missing:
        msg = f"Incomplete: the equation also has {var} = {angle_text(missing[0], unit)} in {_where(problem)} (all solutions: {correction})."
        return _result(FAIL, msg, correction, claim.text, source)
    return _result(PASS, f"Verified: the solutions in {_where(problem)} are {correction}.", correction, claim.text, source)


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------


def _step_set(first: str, last: str, problem: Problem) -> Periodic | list[sp.Expr] | None:
    """The solution set of the step ``first = last``: periodic, a finite list, or None if not judged."""
    var, unit = problem.variable, problem.unit
    text = f"{first} = {last}"
    if unit == "deg":
        if re.search(r"(?<![A-Za-z])pi(?![A-Za-z])", text):
            return None
        first, last = first.replace("°", ""), last.replace("°", "")
    elif "°" in text:
        return None
    params = [p for p in _PARAMS if _param(p).search(text) and p != var.name]
    if len(params) > 1:
        return None
    letters = frozenset({var.name, *params})
    try:
        a, b = parse_math(first, letters), parse_math(last, letters)
    except MathParseError:
        return None
    expr = scale_arguments(a - b, unit)
    if not expr.free_symbols or not expr.free_symbols <= {var, *(sp.Symbol(p) for p in params)} or var not in expr.free_symbols:
        return None
    trig = any(isinstance(f, TRIG_FUNCS) and var in f.free_symbols for f in expr.atoms(sp.Function))
    if params:
        if trig:
            return None
        sol = sp.solve(expr, var)
        if len(sol) != 1:
            return None
        fam = family_of(sol[0], sp.Symbol(params[0]))
        return periodic([fam]) if fam else None
    if trig:
        return solve_periodic(expr, var, unit)
    try:
        poly = sp.Poly(expr, var)
    except sp.PolynomialError:
        return None
    if poly.degree() != 1:
        return None
    root = sp.solve(expr, var)
    return root if len(root) == 1 and not root[0].free_symbols else None


def verify_trig_steps(problem: Problem, answer: str):
    from backend.app.verifiers.steps import (
        _HYPOTHETICAL,
        _STATED_FALSE,
        _SUBSTITUTION,
        StepReport,
        verify_arithmetic,
    )

    report = verify_arithmetic(answer, problem.raw)
    var, unit = problem.variable, problem.unit
    lhs, rhs = problem.equations[0]
    truth = solve_periodic(lhs - rhs, var, unit)
    if truth is None:
        return report
    checks, verified, failed = list(report.checks), set(report.verified_steps), set(report.failed_steps)
    n_checked = report.n_checked
    step_texts = split_steps(normalize_text(answer))
    general = describe_general(truth, var.name, unit)
    for chain in extract_chains(answer):
        step = step_texts[chain.step] if chain.step < len(step_texts) else ""
        if _STATED_FALSE.search(step) or _SUBSTITUTION.search(step) or _HYPOTHETICAL.search(step) or _SKIP_STEP.search(step):
            continue
        with_var = [i for i, s in enumerate(chain.sides) if re.search(rf"(?<![A-Za-z]){re.escape(var.name)}(?![A-Za-z])", s)]
        if not with_var or with_var[0] == len(chain.sides) - 1:
            continue
        first, last = chain.sides[with_var[0]], chain.sides[-1]
        try:
            step_set = _step_set(first, last, problem)
        except (TrigAbstain, ValueError, TypeError, NotImplementedError):
            continue
        if step_set is None:
            continue
        try:
            if isinstance(step_set, list):
                ok = all(contains(truth, v, _tol(decimals_in(last))) for v in step_set)
                shown = describe_values(step_set, var.name, unit)
            else:
                if step_set.empty and truth.empty:
                    ok = True
                else:
                    ok = not step_set.empty and (subset(step_set, truth) or subset(truth, step_set))
                shown = describe_general(step_set, var.name, unit)
        except TrigAbstain:
            continue
        n_checked += 1
        if ok:
            verified.add(chain.step)
            continue
        msg = f"Invalid step: {first.strip()} = {last.strip()} means {shown}, which does not follow from the equation (solution: {general})."
        checks.append(Check("step", FAIL, msg, step=chain.step, expected=general, observed=chain.text))
        failed.add(chain.step)
        break  # later steps build on the wrong one
    return StepReport(checks, verified - failed, failed, report.n_relations, n_checked)


__all__ = ["parse_claim", "verify_trig_final", "verify_trig_steps"]
