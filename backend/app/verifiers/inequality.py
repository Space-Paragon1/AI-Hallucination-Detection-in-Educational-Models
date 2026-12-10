"""Inequalities in one variable: solution sets as unions of intervals.

The final claim ("x < 2", "-1 < x <= 3", "x < -2 or x > 3", "(-oo, 4) ∪ [5, oo)", "all real numbers",
"no solution") is parsed into a set and compared with the exact solution set, endpoint by endpoint,
including whether each endpoint is included. Mismatches are explained in the terms a teacher would
use: a sign that was not reversed, an endpoint that should (not) be included.

Steps are checked only for *linear* inequalities. There every inequality the answer writes in the
unknown is a transformation of the original and must keep its solution set. Quadratic, rational and
absolute-value solutions argue by cases ("for x < 2 the product is positive"), so their intermediate
inequalities are not equivalent to the problem; for those only the final claim (and arithmetic) is checked.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass

import sympy as sp

from backend.app.symbolic.equivalence import decimals_in, pretty, values_match
from backend.app.symbolic.extract import extract_boxed, extract_math_spans, split_steps
from backend.app.symbolic.normalize import normalize_text
from backend.app.symbolic.parser import MathParseError, parse_math
from backend.app.symbolic.problem import Problem
from backend.app.verifiers.base import FAIL, INCONCLUSIVE, PASS, Check

_OPS = {"<": sp.Lt, "<=": sp.Le, ">": sp.Gt, ">=": sp.Ge, "=": sp.Eq}
_REL_SPLIT = re.compile(r"(<=|>=|<|>|(?<![<>!])=(?!=))")
_NO_SOLUTION = re.compile(r"\bno\s+(?:real\s+)?(?:solutions?|values?)\b|\bempty\s+set\b|∅|\bnot\s+solvable\b", re.I)
_ALL_REALS = re.compile(r"\ball\s+real\s+(?:numbers|values)\b|\bevery\s+real\b|\bany\s+real\s+number\b|\(\s*-\s*oo\s*,\s*oo\s*\)", re.I)
_EXCEPT = re.compile(r"\b(?:except|other\s+than|excluding|apart\s+from|but\s+not)\b", re.I)
_UNION = re.compile(r"\bor\b|∪|\bU\b|\bunion\b", re.I)
_INTERSECTION = re.compile(r"\band\b|∩", re.I)
_NOT_A_CLAIM = re.compile(
    r"\b(?:test\w*|try\w*|pick\w*|choos\w*|sample|e\.g\.|for\s+example|plug\w*|check\w*|verif\w*|substitut\w*|"
    r"critical|boundary|endpoints?|zeros?|roots?)\b",
    re.I,
)
# Words that restart the claim: "the critical points are x = 2 and x = 3, so the solution is 2 < x < 3".
_CONCLUSION = re.compile(
    r"\b(?:so|therefore|thus|hence|giving|which\s+gives|the\s+solution(?:\s+set)?\s+is|the\s+answer\s+is|"
    r"final\s+answer)\b",
    re.I,
)
# Between two relations, a lone colon or arrow also restarts it: "With x >= 1: 1 <= x < 3".
_RESTART = re.compile(r"\s*(?::|=>|->)\s*")
_NOT_SOLUTION = re.compile(
    r"\b(?:not\s+(?:a\s+)?solutions?|is\s*n't\s+a\s+solution|fails|does\s*n[o']?t\s+(?:work|satisfy|hold))\b", re.I
)
_STATED_FALSE = re.compile(r"\b(?:false|wrong|incorrect|not\s+(?:true|correct|valid)|reject|discard|contradiction)\b|✗|❌", re.I)


# ---------------------------------------------------------------------------
# Sets
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Piece:
    lo: sp.Expr
    hi: sp.Expr
    lo_open: bool
    hi_open: bool


def solution_set(problem: Problem) -> sp.Set | None:
    var = problem.variable
    result: sp.Set = sp.S.Reals
    try:
        for lhs, op, rhs in problem.relations:
            result = sp.Intersection(result, sp.solveset(_OPS[op](lhs, rhs), var, sp.S.Reals))
    except (NotImplementedError, ValueError, TypeError):
        return None
    return result if pieces(result) is not None else None


def pieces(s: sp.Set) -> list[Piece] | None:
    """Disjoint intervals and points, left to right; None if the set is not a finite union of those."""
    if s is sp.S.EmptySet:
        return []
    parts = s.args if isinstance(s, sp.Union) else (s,)
    out: list[Piece] = []
    for p in parts:
        if isinstance(p, sp.Interval):
            out.append(Piece(p.start, p.end, bool(p.left_open), bool(p.right_open)))
        elif isinstance(p, sp.FiniteSet) and all(v.is_real for v in p.args):
            out.extend(Piece(v, v, False, False) for v in p.args)
        else:
            return None
    try:
        return sorted(out, key=lambda pc: float(pc.lo))
    except TypeError:
        return None


def describe_set(s: sp.Set, var: sp.Symbol) -> str:
    ps = pieces(s)
    if ps is None:
        return sp.sstr(s)
    if not ps:
        return "no solution"
    out = []
    for p in ps:
        lo_inf, hi_inf = p.lo == -sp.oo, p.hi == sp.oo
        if lo_inf and hi_inf:
            return "all real numbers"
        if p.lo == p.hi:
            out.append(f"{var} = {pretty(p.lo)}")
        elif lo_inf:
            out.append(f"{var} {'<' if p.hi_open else '≤'} {pretty(p.hi)}")
        elif hi_inf:
            out.append(f"{var} {'>' if p.lo_open else '≥'} {pretty(p.lo)}")
        else:
            out.append(f"{pretty(p.lo)} {'<' if p.lo_open else '≤'} {var} {'<' if p.hi_open else '≤'} {pretty(p.hi)}")
    return " or ".join(out)


def interval_notation(s: sp.Set) -> str:
    ps = pieces(s)
    if ps is None:
        return sp.sstr(s)
    if not ps:
        return "∅"

    def end(v: sp.Expr) -> str:
        return "∞" if v == sp.oo else "-∞" if v == -sp.oo else pretty(v)

    return " ∪ ".join(
        f"{{{end(p.lo)}}}" if p.lo == p.hi else f"{'(' if p.lo_open else '['}{end(p.lo)}, {end(p.hi)}{')' if p.hi_open else ']'}"
        for p in ps
    )


def _same_point(a: sp.Expr, b: sp.Expr, decimals: int | None) -> bool:
    if a.is_infinite or b.is_infinite:
        return a == b
    return bool(values_match(a, b, decimals))


def compare(claim: list[Piece], truth: list[Piece], decimals: int | None) -> str:
    """'equal', 'endpoints' (same endpoints, different inclusion) or 'different'."""
    if len(claim) != len(truth):
        return "different"
    if not all(_same_point(c.lo, t.lo, decimals) and _same_point(c.hi, t.hi, decimals) for c, t in zip(claim, truth, strict=True)):
        return "different"
    for c, t in zip(claim, truth, strict=True):
        if (not c.lo.is_infinite and c.lo_open != t.lo_open) or (not c.hi.is_infinite and c.hi_open != t.hi_open):
            return "endpoints"
    return "equal"


def _reversed(claim: sp.Set, truth: sp.Set) -> bool:
    """The claim is the other side of the boundary points: the classic unreversed sign."""
    other = pieces(sp.Complement(sp.S.Reals, truth))
    mine = pieces(claim)
    if other is None or mine is None or not other or not mine:
        return False
    return compare(mine, other, None) in ("equal", "endpoints")


# ---------------------------------------------------------------------------
# Reading the claim
# ---------------------------------------------------------------------------


def _endpoint(text: str) -> sp.Expr | None:
    t = text.strip()
    if re.fullmatch(r"\+?\s*oo", t):
        return sp.oo
    if re.fullmatch(r"-\s*oo", t):
        return -sp.oo
    try:
        v = parse_math(t)
    except MathParseError:
        return None
    return v if not v.free_symbols and v.is_real else None


def _intervals(text: str) -> list[tuple[int, int, sp.Set]]:
    """Interval notation, with nested parentheses allowed inside endpoints: (-oo, ((1)/(2))]."""
    found = []
    i = 0
    while i < len(text):
        if text[i] not in "([":
            i += 1
            continue
        depth, comma, j = 0, None, i + 1
        while j < len(text):
            ch = text[j]
            if ch == "(":
                depth += 1
            elif ch == ")" and depth > 0:
                depth -= 1
            elif ch in ")]" and depth == 0:
                break
            elif ch == "," and depth == 0:
                if comma is not None:
                    break
                comma = j
            j += 1
        if j < len(text) and comma is not None and text[j] in ")]":
            lo, hi = _endpoint(text[i + 1 : comma]), _endpoint(text[comma + 1 : j])
            if lo is not None and hi is not None and (lo.is_infinite or hi.is_infinite or bool(lo < hi)):
                found.append((i, j + 1, sp.Interval(lo, hi, text[i] == "(" or lo == -sp.oo, text[j] == ")" or hi == sp.oo)))
                i = j + 1
                continue
        i += 1
    return found


def _num_text(v: sp.Expr) -> str:
    return pretty(v)


def _relation_set(span: str, var: sp.Symbol) -> sp.Set | None:
    """A relation that isolates the variable: x < 2, 2 >= x, -1 < x <= 3, x = 4, x ≠ 3."""
    m = re.fullmatch(rf"\s*{re.escape(var.name)}\s*≠\s*(.+)", span)
    if m:
        point = _endpoint(m.group(1))
        return None if point is None or point.is_infinite else sp.Complement(sp.S.Reals, sp.FiniteSet(point))
    parts = _REL_SPLIT.split(span)
    sides, ops = [p.strip() for p in parts[0::2]], parts[1::2]
    if not ops or len(ops) > 2 or (len(ops) == 2 and "=" in ops):
        return None
    var_idx = [k for k, s in enumerate(sides) if s == var.name]
    if len(var_idx) != 1 or (len(ops) == 2 and var_idx[0] != 1):
        return None
    result: sp.Set = sp.S.Reals
    for k, op in enumerate(ops):
        a, b = sides[k], sides[k + 1]
        ea = var if a == var.name else _endpoint(a)
        eb = var if b == var.name else _endpoint(b)
        if ea is None or eb is None:
            return None
        result = sp.Intersection(result, sp.solveset(_OPS[op](ea, eb), var, sp.S.Reals))
    return result


@dataclass
class Claim:
    set: sp.Set
    text: str
    decimals: int | None


def parse_claim(region: str, var: sp.Symbol) -> Claim | None:
    if _NO_SOLUTION.search(region):
        return Claim(sp.S.EmptySet, "no solution", None)
    if _ALL_REALS.search(region):
        rest = _EXCEPT.split(region, maxsplit=1)
        if len(rest) == 1:
            return Claim(sp.S.Reals, "all real numbers", None)
        # "all real numbers except 3" (and possibly "x < 3 or x > 3" after it).
        points = [_endpoint(t) for t in re.findall(r"-?\s*\d+(?:\.\d+)?(?:\s*/\s*\d+)?", rest[1].split(":")[0])]
        if points and all(p is not None for p in points):
            return Claim(sp.Complement(sp.S.Reals, sp.FiniteSet(*points)), f"all real numbers except {', '.join(_num_text(p) for p in points)}", None)
        return None
    items: list[tuple[int, int, sp.Set, str]] = [(a, b, s, region[a:b]) for a, b, s in _intervals(region)]
    # "x ≠ 3": the sign is not a math character for span extraction, so read it directly.
    for m in re.finditer(rf"(?<![\w.]){re.escape(var.name)}\s*≠\s*-?\s*[\w./()]+", region):
        text = m.group(0).rstrip(".,")
        s = _relation_set(text, var)
        if s is not None:
            items.append((m.start(), m.start() + len(text), s, text))
    taken = [(a, b) for a, b, _, _ in items]
    pos = 0
    for span in extract_math_spans(region):
        start = region.find(span, pos)
        if start < 0:
            continue
        pos = start + len(span)
        if any(a <= start < b for a, b in taken):
            continue
        for piece in re.split(r"\s*,\s*", span):
            s = _relation_set(piece, var)
            if s is not None:
                at = region.find(piece, start)
                items.append((at, at + len(piece), s, piece))
    if not items:
        return None
    items.sort(key=lambda it: it[0])
    result, texts = items[0][2], [items[0][3]]
    for prev, cur in itertools.pairwise(items):
        between = region[prev[1] : cur[0]]
        if _UNION.search(between):
            joiner = "∪" if re.search(r"∪|\bU\b|union", between, re.I) else "or"
            result, texts = sp.Union(result, cur[2]), [*texts, joiner, cur[3]]
        elif _INTERSECTION.search(between) and not _CONCLUSION.search(between):
            result, texts = sp.Intersection(result, cur[2]), [*texts, "and", cur[3]]
        elif _CONCLUSION.search(between) or _RESTART.fullmatch(between):
            result, texts = cur[2], [cur[3]]  # what came before was not the answer
        elif result == cur[2]:
            texts = [*texts, "i.e.", cur[3]]  # the same set restated: "x < 4, i.e. (-oo, 4)"
        else:
            return None  # "x > 2, x < 5": a list whose meaning is ambiguous
    decimals = max((d for d in (decimals_in(t) for t in texts) if d is not None), default=None)
    return Claim(result, " ".join(texts), decimals)


def _claim_region(answer: str, var: sp.Symbol) -> tuple[Claim, str] | None:
    boxed = extract_boxed(answer)
    if boxed:
        claim = parse_claim(normalize_text(boxed), var)
        return (claim, "boxed") if claim else None
    for step in reversed(split_steps(normalize_text(answer))):
        # "Critical points 2 and 3, so x < 2 or x > 3": the part after the last conclusion word is the claim,
        # even when the part before it is setup.
        marks = list(_CONCLUSION.finditer(step))
        candidates = [step[marks[-1].end() :]] if marks else []
        for text in [*candidates, step]:
            if _NOT_A_CLAIM.search(text) or _STATED_FALSE.search(text) or _NOT_SOLUTION.search(text):
                continue
            claim = parse_claim(text, var)
            if claim is not None:
                return claim, "last_claim"
    return None


# ---------------------------------------------------------------------------
# Verifiers
# ---------------------------------------------------------------------------


def _phrase(s: sp.Set, var: sp.Symbol) -> str:
    """'x < 2, i.e. (-∞, 2)'; 'no solution'; 'all real numbers'."""
    described = describe_set(s, var)
    return described if described in ("no solution", "all real numbers") else f"{described}, i.e. {interval_notation(s)}"


def _verified_message(correction: str) -> str:
    if correction == "no solution":
        return "Verified: the inequality has no solution."
    if correction == "all real numbers":
        return "Verified: every real number is a solution."
    return f"Verified: the solution is {correction}."


def _as_written(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("<=", "≤").replace(">=", "≥").replace("-oo", "-∞").replace("oo", "∞")).strip()


def _is_linear(problem: Problem) -> bool:
    var = problem.variable
    for lhs, _, rhs in problem.relations:
        expr = sp.together(lhs - rhs)
        num, den = sp.fraction(expr)
        if var in den.free_symbols or expr.has(sp.Abs):
            return False
        try:
            poly = sp.Poly(sp.expand(num), var) if num.free_symbols else None
        except sp.PolynomialError:
            return False  # 8^n > 1000: not a polynomial at all
        if poly is not None and poly.degree() > 1:
            return False
    return True


def verify_inequality_final(problem: Problem, answer: str):
    from backend.app.verifiers.final_answer import FinalResult

    var = problem.variable
    truth = solution_set(problem)
    truth_pieces = pieces(truth) if truth is not None else None
    correction = _phrase(truth, var) if truth_pieces is not None else None
    found = _claim_region(answer, var)
    if found is None:
        return FinalResult(Check("final_answer", INCONCLUSIVE, f"Could not find a solution set for {var}."), correction=correction)
    claim, source = found
    claimed = _as_written(claim.text)
    claim_pieces = pieces(claim.set)
    if truth_pieces is None or claim_pieces is None:
        return FinalResult(Check("final_answer", INCONCLUSIVE, "Could not solve the inequality to verify this claim."), claimed=claimed, source=source)
    verdict = compare(claim_pieces, truth_pieces, claim.decimals)
    if verdict == "equal":
        return FinalResult(
            Check("final_answer", PASS, _verified_message(correction), expected=correction, observed=claimed),
            correction=correction,
            claimed=claimed,
            source=source,
        )
    if verdict == "endpoints":
        pairs = list(zip(claim_pieces, truth_pieces, strict=True))
        wrong = [(t.lo, t.lo_open) for c, t in pairs if not t.lo.is_infinite and c.lo_open != t.lo_open]
        wrong += [(t.hi, t.hi_open) for c, t in pairs if not t.hi.is_infinite and c.hi_open != t.hi_open]
        value, is_open = wrong[0]
        why = "is not part of the solution (strict inequality)" if is_open else "is part of the solution (the inequality includes equality)"
        msg = f"The endpoint {var} = {pretty(value)} {why}: the solution is {correction}, but the answer claims {claimed}."
    elif _reversed(claim.set, truth):
        msg = f"The answer gives the wrong side of the boundary: the solution is {correction}, but the answer claims {claimed}."
        if _is_linear(problem):
            msg += " Multiplying or dividing both sides by a negative number reverses the inequality sign."
    else:
        msg = f"The solution is {correction}, but the answer claims {claimed}."
    return FinalResult(
        Check("final_answer", FAIL, msg, expected=correction, observed=claimed),
        correction=correction,
        claimed=claimed,
        source=source,
    )


def _step_relations(step: str, var: sp.Symbol) -> list[tuple[sp.Set, str, int]]:
    """Inequalities in the unknown written in one step, with their number of relation signs (0 for a union
    "A or B", which is one claim)."""
    found: list[tuple[int, int, sp.Set, str, int]] = []
    pos = 0
    for span in extract_math_spans(step):
        start = step.find(span, pos)
        pos = start + len(span) if start >= 0 else pos
        parts = re.split(r"(<=|>=|<|>)", span)
        sides, ops = [p.strip() for p in parts[0::2]], parts[1::2]
        if not ops or len(ops) > 2 or not all(sides) or "=" in re.sub(r"<=|>=", "", span):
            continue
        try:
            exprs = [parse_math(side, {var.name}) for side in sides]
        except MathParseError:
            continue
        if set().union(*(e.free_symbols for e in exprs)) != {var}:
            continue
        try:
            rel_set: sp.Set = sp.S.Reals
            for k, op in enumerate(ops):
                rel_set = sp.Intersection(rel_set, sp.solveset(_OPS[op](exprs[k], exprs[k + 1]), var, sp.S.Reals))
        except (NotImplementedError, ValueError, TypeError):
            continue
        if pieces(rel_set) is not None:
            found.append((start, start + len(span), rel_set, span, len(ops)))
    merged: list[tuple[sp.Set, str, int]] = []
    for k, (a, _end, rel_set, text, n_ops) in enumerate(found):
        if k and re.fullmatch(r"\s*(?:,\s*)?or\s*", step[found[k - 1][1] : a], re.I):
            prev_set, prev_text, _ = merged.pop()
            merged.append((sp.Union(prev_set, rel_set), f"{prev_text} or {text}", 0))
        else:
            merged.append((rel_set, text, n_ops))
    return merged


def _subset(a: sp.Set, b: sp.Set) -> bool | None:
    """a ⊆ b, decided by an empty difference (SymPy's is_subset returns None for unions of intervals)."""
    try:
        rest = pieces(sp.Complement(a, b))
    except (TypeError, ValueError):
        return None
    return None if rest is None else not rest


def _consistent(step_set: sp.Set, truth: sp.Set, union: bool) -> bool:
    """A case is a subset of the solution and one half of a compound a superset; anything else is wrong.
    A union ("A or B") claims to be the solution or part of it, so it may not be larger than the solution:
    "x - 2 < 3 or x - 2 > -3" for |x - 2| < 3 is the wrong connective."""
    if step_set is sp.S.EmptySet and truth is not sp.S.EmptySet:
        return False  # "-2 > x >= 3": a step that has no solution when the problem has some
    inside = _subset(step_set, truth)
    outside = False if union else _subset(truth, step_set)
    if inside is None or outside is None:
        return True  # undecided: never flag
    if outside and not inside:
        # One half of a compound keeps some of the solution's boundary points and drops the others: a
        # superset with a boundary of its own ("-3/2 <= x <= 19/2" for [-3/2, 15/2]) is a wrong step.
        own = _boundary(step_set)
        if own is not None and (bounds := _boundary(truth)) is not None and not own <= bounds:
            return False
    return inside or outside


def _boundary(s: sp.Set) -> set | None:
    """The finite boundary points of a set, or None if SymPy cannot list them."""
    try:
        b = s.boundary
    except (NotImplementedError, TypeError, ValueError):
        return None
    if not isinstance(b, sp.FiniteSet):
        return None if b is not sp.S.EmptySet else set()
    return {sp.nsimplify(p) for p in b if p.is_finite}


def _partial_sets(problem: Problem) -> list[sp.Set]:
    """For a system, the sets a step may describe: one inequality's relation, or several of them together
    ("x > 2" after solving the first inequality, "2 < x <= 5" at the end)."""
    var = problem.variable
    singles = []
    for lhs, op, rhs in problem.relations:
        try:
            singles.append(sp.solveset(_OPS[op](lhs, rhs), var, sp.S.Reals))
        except (NotImplementedError, ValueError, TypeError):
            return []
    out = []
    for r in range(1, len(singles) + 1):
        for combo in itertools.combinations(singles, r):
            s = sp.Intersection(*combo) if len(combo) > 1 else combo[0]
            if pieces(s) is not None:
                out.append(s)
    return out


def _same_integers(a: sp.Set, b: sp.Set) -> bool:
    from backend.app.symbolic.value import integer_runs

    ra, rb = integer_runs(a), integer_runs(b)
    return ra is not None and ra == rb


def verify_inequality_steps(problem: Problem, answer: str, integer: bool = False):
    """Steps of an inequality (or system). With ``integer``, the question asks about the integers in the
    solution set, so a step that keeps those integers is valid too: "x > 5, so x >= 6"."""
    from backend.app.verifiers.steps import _SUBSTITUTION, StepReport, verify_arithmetic

    report = verify_arithmetic(answer, problem.raw)
    var = problem.variable
    truth = solution_set(problem)
    truth_pieces = pieces(truth) if truth is not None else None
    if truth_pieces is None:
        return report
    # A linear inequality is transformed, never split into cases: a step written with as many relation signs
    # as the problem ("-4 < 2x <= 6" for "-3 < 2x + 1 <= 7") must keep its solution set exactly. Otherwise a
    # step may be one case (a subset) or one half of a compound (a superset), and only a step that is
    # neither is wrong.
    linear = _is_linear(problem)
    partial = _partial_sets(problem) if problem.groups else []
    checks, verified, failed = list(report.checks), set(report.verified_steps), set(report.failed_steps)
    n_rel, n_checked = report.n_relations, report.n_checked
    previous = None
    for idx, step in enumerate(split_steps(normalize_text(answer))):
        if _SUBSTITUTION.search(step) or _NOT_A_CLAIM.search(step) or _STATED_FALSE.search(step):
            continue
        for step_set, text, n_ops in _step_relations(step, var):
            n_rel += 1
            n_checked += 1
            exact = linear and n_ops == len(problem.relations)
            same = compare(pieces(step_set), truth_pieces, decimals_in(text)) == "equal"
            if problem.groups:
                # A system: a linear step must describe one inequality or several together; a nonlinear one
                # may also be a case of, or one half of, any of those.
                same = same or any(compare(pieces(step_set), pieces(s), decimals_in(text)) == "equal" for s in partial)
                exact = linear or not partial
                if not same and not linear:
                    same = any(_consistent(step_set, s, union=n_ops == 0) for s in partial)
            if integer and not same:
                same = any(_same_integers(step_set, s) for s in [truth, *partial])
            if same or (not exact and _consistent(step_set, truth, union=n_ops == 0)):
                verified.add(idx)
                previous = text
                continue
            source = f"from {previous}" if previous else "from the original inequality"
            msg = f"Invalid step: {text} means {describe_set(step_set, var)}, which does not follow {source} (solution: {describe_set(truth, var)})."
            if _reversed(step_set, truth):
                msg += (
                    " The inequality sign must be reversed when multiplying or dividing by a negative number."
                    if exact
                    else " It describes the wrong side of the boundary points."
                )
            checks.append(Check("step", FAIL, msg, step=idx, expected=describe_set(truth, var), observed=text))
            failed.add(idx)
            return StepReport(checks, verified - failed, failed, n_rel, n_checked)
    return StepReport(checks, verified - failed, failed, n_rel, n_checked)
