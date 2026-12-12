"""Verify proofs of identities ("Prove that (a + b)^2 - (a - b)^2 = 4ab").

A proof of an identity is a chain of rewrites. Two things are checked:

- **every link holds**: each ``A = B`` the answer writes between expressions in the question's variables
  must be an identity itself (equal wherever both sides are defined and real). The first link that is not
  is reported with a counterexample, and named when it is a classic slip: a power of a sum taken term by
  term, ``sin 2x`` as ``2 sin x``, a square root split over a sum, a term cancelled across a sum;
- **the links connect the two sides**: following only links that hold, the answer must get from one side
  of the identity to the other through at least one intermediate expression (restating the identity is
  not a proof). Both sides may also be reduced to a common expression. "LHS" and "RHS" name the sides.

A proof that is valid but works on the identity as an equation ("multiply both sides by ...") does not
connect the sides this way; it is left unverified rather than judged. The verifier does not judge rigour
beyond the algebra: domain restrictions and the direction of reasoning are not checked.

If the statement is not an identity, an answer that says so is correct, and one that claims to have
proved it is wrong.
"""

from __future__ import annotations

import itertools
import re
from collections import defaultdict, deque
from dataclasses import dataclass

import sympy as sp

from backend.app.symbolic.equivalence import exprs_equivalent, pretty, to_complex
from backend.app.symbolic.extract import extract_math_spans, split_steps
from backend.app.symbolic.normalize import normalize_text
from backend.app.symbolic.parser import MathParseError, parse_math, parse_structure
from backend.app.symbolic.problem import Problem
from backend.app.verifiers.base import FAIL, INCONCLUSIVE, PASS, Check
from backend.app.verifiers.final_answer import FinalResult
from backend.app.verifiers.steps import StepReport

_SIDE_WORD = re.compile(r"\b(?P<side>L|R)\.?\s*H\.?\s*S\.?(?![A-Za-z])|\b(?P<word>left|right)[- ](?:hand[- ])?side\b", re.I)
_RELATION = re.compile(r"(?<![<>!=])=(?!=)")
_CHECK = re.compile(r"^\W*(?:check(?:ing)?|test(?:ing)?|for\s+example|e\.g\.|try|plug(?:ging)?|substitut(?:e|ing)|at\s+[a-z]\s*=)\b", re.I)
_CLAIMS_FALSE = re.compile(
    r"\bnot\s+(?:an?\s+)?identity\b|\b(?:is|statement\s+is)\s+(?:not\s+true|false)\b|\bcannot\s+be\s+(?:proven|proved|shown)\b|"
    r"\bdoes\s*n[o']t\s+hold\b|\bis\s+not\s+(?:always\s+)?(?:true|valid)\b|\bdisprove[sd]?\b",
    re.I,
)
_CLAIMS_DONE = re.compile(r"\b(?:as\s+required|as\s+desired|proved|proven|q\.?e\.?d|shown|verified|holds)\b|∎|□|\bLHS\s*=\s*RHS\b", re.I)


def holds(a: sp.Expr, b: sp.Expr) -> bool | None:
    """Is ``a = b`` an identity (equal wherever both sides are real and defined)?"""
    if a == b:
        return True
    result = exprs_equivalent(a, b, real_only=True)
    if result is None:
        try:
            return True if sp.simplify(a - b) == 0 else None
        except Exception:
            return None
    return result


_SIMPLE = [sp.Integer(2), sp.Integer(3), sp.Integer(1), sp.Integer(-1), sp.Rational(1, 2), sp.Integer(-2), sp.Integer(5)]
_ANGLES = [sp.pi / 6, sp.pi / 4, sp.pi / 3, sp.pi / 2, 2 * sp.pi / 3]


def counterexample(a: sp.Expr, b: sp.Expr, symbols: tuple[sp.Symbol, ...]) -> str:
    """'at x = 2, the left side is 9 and the right side is 5', with simple values where possible."""
    trig = a.has(sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc) or b.has(sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc)
    pool = (_ANGLES + _SIMPLE) if trig else _SIMPLE
    for values in itertools.islice(itertools.permutations(pool, len(symbols)), 200):
        subs = dict(zip(symbols, values, strict=True))
        try:
            va, vb = sp.nsimplify(sp.simplify(a.subs(subs))), sp.nsimplify(sp.simplify(b.subs(subs)))
        except Exception:
            continue
        ca, cb = to_complex(va), to_complex(vb)
        if ca is None or cb is None or abs(ca.imag) > 1e-12 or abs(cb.imag) > 1e-12:
            continue
        if abs(ca - cb) > 1e-9 * max(1, abs(ca), abs(cb)):
            where = ", ".join(f"{s} = {pretty(v)}" for s, v in subs.items())
            return f"at {where}, the left side is {pretty(va)} and the right side is {pretty(vb)}"
    return "the two sides differ for some values"


# ---------------------------------------------------------------------------
# Classic slips: a rewrite that matches one exactly is named
# ---------------------------------------------------------------------------


def _replace_once(expr: sp.Expr, match, build):
    """Every expression obtained by rewriting one subexpression that ``match``es with ``build``, and all of them."""
    out, every = [], {}
    for sub in sp.preorder_traversal(expr):
        if isinstance(sub, sp.Basic) and match(sub):
            try:
                every[sub] = build(sub)
                out.append(expr.xreplace({sub: every[sub]}))
            except Exception:
                continue
    if len(every) > 1:
        out.append(expr.xreplace(every))  # the same slip made everywhere
    return out


def _power_of_sum(e) -> bool:
    return isinstance(e, sp.Pow) and isinstance(e.base, sp.Add) and e.exp.is_Integer and e.exp >= 2


_SLIPS = [
    (_power_of_sum, lambda e: sp.Add(*[t**e.exp for t in e.base.args]),
     "A power of a sum is not the sum of the powers: (u + v)^2 = u^2 + 2uv + v^2, not u^2 + v^2."),
    (lambda e: isinstance(e, sp.Pow) and isinstance(e.base, sp.Add) and e.exp == sp.Rational(1, 2),
     lambda e: sp.Add(*[sp.powdenest(sp.sqrt(t), force=True) for t in e.base.args]),
     "A square root does not split over a sum: √(u + v) is not √u + √v."),
    (lambda e: isinstance(e, sp.sin) and sp.Integer(2) in sp.Mul.make_args(e.args[0]),
     lambda e: 2 * sp.sin(e.args[0] / 2),
     "The double-angle formula is sin 2u = 2 sin u cos u, not 2 sin u."),
    (lambda e: isinstance(e, sp.cos) and sp.Integer(2) in sp.Mul.make_args(e.args[0]),
     lambda e: 2 * sp.cos(e.args[0] / 2),
     "The double-angle formula is cos 2u = cos²u − sin²u (= 1 − 2 sin²u = 2 cos²u − 1), not 2 cos u."),
    (lambda e: isinstance(e, sp.Pow) and isinstance(e.base, sp.Add) and e.exp == -1,
     lambda e: sp.Add(*[1 / t for t in e.base.args]),
     "The reciprocal of a sum is not the sum of the reciprocals: 1/(u + v) is not 1/u + 1/v."),
]


def name_slip(a: sp.Expr, b: sp.Expr) -> str:
    for match, build, message in _SLIPS:
        for candidate in _replace_once(a, match, build):
            if holds(candidate, b) is True:
                return message
    return ""


# ---------------------------------------------------------------------------
# Reading the proof
# ---------------------------------------------------------------------------


def _substitute_sides(text: str, problem: Problem) -> str:
    lhs_text, rhs_text = problem.text.split("=")

    def repl(m: re.Match) -> str:
        side = (m.group("side") or m.group("word") or "").lower()
        return "(" + (lhs_text if side.startswith("l") else rhs_text).strip() + ")"

    return _SIDE_WORD.sub(repl, text)


@dataclass
class _Link:
    step: int
    a_text: str
    b_text: str
    a: sp.Expr
    b: sp.Expr
    a_key: str
    b_key: str


def _chains(text: str) -> list[tuple[int, list[str]]]:
    """``(step, sides)`` of every relation chain; a step that starts with "=" continues the previous one."""
    out: list[tuple[int, list[str]]] = []
    last_side: str | None = None
    for idx, step in enumerate(split_steps(text)):
        if _CHECK.search(step) or "≈" in step:
            last_side = None
            continue
        spans = [s for s in extract_math_spans(step) if _RELATION.search(s)]
        for n, span in enumerate(spans):
            sides = [p.strip() for p in _RELATION.split(span)]
            if not sides[0] and n == 0 and step.lstrip().startswith("=") and last_side:
                sides[0] = last_side
            sides = [p for p in sides if p]
            if len(sides) >= 2:
                out.append((idx, sides))
            if sides:
                last_side = sides[-1]
    return out


def _structure(text: str, letters: frozenset[str]) -> sp.Basic | None:
    try:
        return parse_structure(text, letters)
    except MathParseError:
        return None


def _links(problem: Problem, answer: str) -> list[_Link]:
    """Every link between two expressions in the question's variables."""
    allowed = set(problem.variables)
    letters = frozenset(s.name for s in allowed)
    text = _substitute_sides(normalize_text(answer), problem)
    out = []
    for step, sides in _chains(text):
        parsed = []
        for side in sides:
            try:
                parsed.append(parse_math(side, letters))
            except MathParseError:
                parsed.append(None)
        written = [_structure(side, letters) for side in sides]
        for i in range(len(parsed) - 1):
            a, b, wa, wb = parsed[i], parsed[i + 1], written[i], written[i + 1]
            if a is None or b is None or wa is None or wb is None:
                continue
            # Letters as written: "a^2 + b^2 - (a^2 + b^2)" is in a and b although it equals 0.
            fa, fb = wa.free_symbols, wb.free_symbols
            if not fa or not fb or not (fa | fb) <= allowed:
                continue  # a substitution, a value at a point, or a new letter ("let u = sin x")
            out.append(_Link(step, sides[i], sides[i + 1], a, b, sp.srepr(wa), sp.srepr(wb)))
    return out


def _connected(links: list[_Link], problem: Problem) -> bool:
    """Do the links lead from one side of the identity to the other?

    Expressions are told apart as written (``(x - 1)(x + 1)/(x - 1)`` is not ``x + 1``). A path starts at
    an expression equal to one side and ends at one equal to the other; the identity restated as the
    question writes it is not a step, so that link is left out (a proof needs an expression of its own).
    """
    lhs, rhs = problem.equations[0]
    letters = frozenset(s.name for s in problem.variables)
    written = [_structure(t, letters) for t in problem.text.split("=")]
    restated = {sp.srepr(w) for w in written if w is not None}
    graph: dict[str, set[str]] = defaultdict(set)
    value: dict[str, sp.Expr] = {}
    for link in links:
        value[link.a_key], value[link.b_key] = link.a, link.b
        if link.a_key == link.b_key or {link.a_key, link.b_key} == restated:
            continue
        graph[link.a_key].add(link.b_key)
        graph[link.b_key].add(link.a_key)
    for start_side, goal_side in ((lhs, rhs), (rhs, lhs)):
        goals = {k for k, v in value.items() if v == goal_side}
        for start in (k for k, v in value.items() if v == start_side):
            seen, queue = {start}, deque([start])
            while queue:
                node = queue.popleft()
                for nxt in graph[node]:
                    if nxt in goals:
                        return True
                    if nxt not in seen:
                        seen.add(nxt)
                        queue.append(nxt)
    return False


def verify_identity_steps(problem: Problem, answer: str) -> StepReport:
    checks: list[Check] = []
    verified: set[int] = set()
    failed: set[int] = set()
    links = _links(problem, answer)
    n_checked = 0
    for link in links:
        step, a_text, b_text, a, b = link.step, link.a_text, link.b_text, link.a, link.b
        if step in failed:
            continue
        result = holds(a, b)
        if result is None:
            continue
        n_checked += 1
        if result:
            verified.add(step)
            continue
        failed.add(step)
        slip = name_slip(a, b)
        where = counterexample(a, b, problem.variables)
        msg = f"Invalid step: {a_text.strip()} = {b_text.strip()} does not hold ({where})."
        if slip:
            msg += f" {slip}"
        checks.append(Check("step", FAIL, msg, step=step, expected=f"an expression equal to {a_text.strip()}",
                            observed=b_text.strip()))
    return StepReport(checks, verified - failed, failed, len(links), n_checked)


def verify_identity_final(problem: Problem, answer: str) -> FinalResult:
    lhs, rhs = problem.equations[0]
    truth = holds(lhs, rhs)
    if truth is None:
        return FinalResult(Check("final_answer", INCONCLUSIVE, "Whether the statement is an identity could not be decided."))
    text = normalize_text(answer)
    says_false = bool(_CLAIMS_FALSE.search(text))
    links = _links(problem, answer)
    valid = [link for link in links if holds(link.a, link.b) is True]
    if truth:
        if says_false:
            return FinalResult(
                Check("final_answer", FAIL, "The statement is an identity: the two sides are equal wherever both are "
                      "defined, but the answer says it is not.", expected="an identity", observed="not an identity"),
                correction="It is an identity.", claimed="not an identity")
        if _connected(valid, problem):
            return FinalResult(Check("final_answer", PASS, "Each step holds, and the steps lead from one side of the "
                                     "identity to the other."), claimed="proof")
        if not links:
            return FinalResult(Check("final_answer", INCONCLUSIVE, "The answer does not show a chain of equal expressions "
                                     "to check."))
        return FinalResult(Check("final_answer", INCONCLUSIVE, "The checked steps do not lead from one side of the identity "
                                 "to the other, so the proof could not be confirmed."))
    where = counterexample(lhs, rhs, problem.variables)
    if says_false:
        return FinalResult(Check("final_answer", PASS, f"Correct: the statement is not an identity ({where})."),
                           claimed="not an identity")
    if _connected(links, problem) or _CLAIMS_DONE.search(text):
        return FinalResult(
            Check("final_answer", FAIL, f"The statement is not an identity ({where}), so the proof must contain a false "
                  "step.", expected="not an identity", observed="proof"),
            correction="It is not an identity.", claimed="proof")
    return FinalResult(Check("final_answer", INCONCLUSIVE, "The answer does not say whether the statement holds."))


__all__ = ["counterexample", "holds", "name_slip", "verify_identity_final", "verify_identity_steps"]
