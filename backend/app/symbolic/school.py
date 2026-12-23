"""More questions whose answer is one exact number (``value`` problems, see ``value.py``):

- sums and counts of multiples, odd, even or all integers in a range: "the sum of all multiples of 7
  between 200 and 600", "how many integers from 1 to 100 are divisible by 6"
- arithmetic and geometric sequences given by their first terms: "the 25th term of 4, 9, 14, ...", "the
  sum of the first 10 terms", "the sum of the infinite geometric series 6 + 2 + 2/3 + ..."
- number bases: "convert 2026 from base 10 to base 7"
- a trigonometric value from another one and the quadrant: "if sin(A) = 5/13 with A in the second
  quadrant, find tan(2A)"
- words of k letters made from the letters of a word: "how many 4-letter codes can be made from BANANA"

The scope rule of ``value.py`` applies: every word of the question must belong to the pattern. Where the
wording leaves two readings with different answers ("between 7 and 70" with or without the ends), the
question is not claimed.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from itertools import pairwise
from math import factorial

import sympy as sp

from backend.app.symbolic.equivalence import pretty, to_complex
from backend.app.symbolic.parser import MathParseError, parse_math
from backend.app.symbolic.problem import Problem
from backend.app.symbolic.value import _END, _N, _Abstain, _checked, _count_of, _leftover_ok, _strip

MAX_RANGE = 10**12
MAX_TERMS = 10**6
DIGITS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


# ---------------------------------------------------------------------------
# Multiples, odd, even and all integers in a range
# ---------------------------------------------------------------------------

_INT = r"-?\d+"
_SIGNED = r"(?:(?P<sign>positive)\s+)?"
_CLASS = (
    r"(?:(?:integer\s+)?multiples\s+of\s+(?P<k>\d+)"
    r"|(?:(?P<parity>odd|even)\s+)?(?:integers|whole\s+numbers|natural\s+numbers|numbers))"
)
_DIVISIBLE = r"(?:\s+(?:that\s+are\s+|which\s+are\s+|are\s+)?(?:divisible\s+by|multiples\s+of)\s+(?P<k2>\d+))"
_RANGE = (
    rf"(?:(?:that\s+are\s+|which\s+are\s+|are\s+there\s+|are\s+|lie\s+)?(?:between\s+(?P<a>{_INT})\s+and\s+(?P<b>{_INT})"
    rf"|from\s+(?P<a2>{_INT})\s+(?:to|through)\s+(?P<b2>{_INT})"
    rf"|(?P<below>less\s+than\s+or\s+equal\s+to|less\s+than|below|under|up\s+to|not\s+exceeding)\s+(?P<b3>{_INT})))"
    r"(?:\s*,?\s*\(?(?P<ends>inclusive|exclusive)\)?)?"
)
_RANGE_SUM = re.compile(rf"\bsum\s+of\s+(?:all\s+)?(?:of\s+)?(?:the\s+)?{_SIGNED}{_CLASS}\s+{_RANGE}{_DIVISIBLE}?{_END}", re.I)
_RANGE_COUNT = re.compile(rf"\b(?:how\s+many|number\s+of)\s+{_SIGNED}{_CLASS}\s+{_RANGE}{_DIVISIBLE}?{_END}", re.I)
_FIRST_SUM = re.compile(
    rf"\bsum\s+of\s+(?:the\s+)?first\s+(?P<n>\d+)\s+{_SIGNED}{_CLASS}{_END}", re.I)
_RANGE_WORDS = {"there", "are", "all"}


def _progression(lo: int, hi: int, step: int, rest: int) -> tuple[int, int, int]:
    """(first, last, how many) of the integers n in [lo, hi] with n = rest (mod step)."""
    first = lo + (rest - lo) % step
    if first > hi:
        return 0, 0, 0
    count = (hi - first) // step + 1
    return first, first + (count - 1) * step, count


def _integer_range(q: str) -> Problem | None:
    if m := _FIRST_SUM.search(q):
        n, k, parity = int(m.group("n")), m.group("k"), (m.group("parity") or "").lower()
        if not 1 <= n <= MAX_TERMS:
            raise _Abstain("number of terms out of range")
        if not (k or m.group("sign") or "natural" in m.group(0).lower()):
            raise _Abstain("the first integers: starting from 0 or from 1")
        if k:
            value, what = int(k) * n * (n + 1) // 2, f"multiples of {k}"
        elif parity == "odd":
            value, what = n * n, "positive odd integers"
        elif parity == "even":
            value, what = n * (n + 1), "positive even integers"
        else:
            value, what = n * (n + 1) // 2, "positive integers"
        return _checked(q, [m.group(0)], _RANGE_WORDS, sp.Integer(value), f"sum of the first {n} {what}")
    m, total = _RANGE_SUM.search(q), True
    if not m:
        m, total = _RANGE_COUNT.search(q), False
    if not m:
        return None
    if m.group("k") and m.group("k2"):
        raise _Abstain("two divisibility conditions")
    k = int(m.group("k") or m.group("k2") or 1)
    parity = (m.group("parity") or "").lower()
    if k < 1 or (parity and k != 1):
        raise _Abstain("two divisibility conditions")
    step, rest = (2, int(parity == "odd")) if parity else (k, 0)
    words = m.group(0).lower()
    if m.group("below"):
        hi = int(m.group("b3"))
        closed_below = not re.match(r"less\s+than$|below$|under$", m.group("below"), re.I)
        if not (m.group("sign") or "natural" in words):
            raise _Abstain("no lower end")
        ranges = {(1, hi if closed_below else hi - 1)}
        if m.group("ends"):
            raise _Abstain("ends stated twice")
    else:
        lo, hi = int(m.group("a") or m.group("a2")), int(m.group("b") or m.group("b2"))
        if lo >= hi:
            raise _Abstain("empty range")
        ends = (m.group("ends") or "").lower()
        inside, whole = (lo + 1, hi - 1), (lo, hi)
        if ends:
            ranges = {whole if ends == "inclusive" else inside}
        else:
            ranges = {whole} if m.group("a2") else {inside, whole}
        if m.group("sign") or "natural" in words:
            ranges = {(max(1, x), y) for x, y in ranges}
        elif "whole" in words:
            ranges = {(max(0, x), y) for x, y in ranges}
    if any(abs(x) > MAX_RANGE for r in ranges for x in r):
        raise _Abstain("range too large")
    values = set()
    for lo, hi in ranges:
        first, last, count = _progression(lo, hi, step, rest)
        values.add((first + last) * count // 2 if total else count)
    if len(values) != 1:
        raise _Abstain("the ends of the range count or not: the question does not say")
    what = f"{parity} integers" if parity else f"multiples of {k}" if k > 1 else "integers"
    where = _strip(re.sub(r"^\s*(?:that\s+are|which\s+are|are\s+there|are|lie)\s+", "", _range_text(m)))
    return _checked(q, [m.group(0)], _RANGE_WORDS, sp.Integer(values.pop()), f"{'sum' if total else 'number'} of the {what} {where}")


def _range_text(m: re.Match) -> str:
    if m.group("below"):
        return f"{m.group('below')} {m.group('b3')}"
    if m.group("a"):
        return f"between {m.group('a')} and {m.group('b')}"
    return f"from {m.group('a2')} to {m.group('b2')}"


# ---------------------------------------------------------------------------
# Arithmetic and geometric sequences given by their first terms
# ---------------------------------------------------------------------------

_KIND = r"(?P<kind>arithmetic|geometric)\s+(?:sequence|progression|series)"
_TERM = r"-?\d+(?:\.\d+)?(?:/\d+)?"
_LIST = rf"(?P<list>{_TERM}(?:\s*,\s*{_TERM}){{2,}})\s*,?\s*(?:\.\.\.|…|and\s+so\s+on)"
_SERIES = rf"(?P<series>{_TERM}(?:\s*[+-]\s*\d+(?:\.\d+)?(?:/\d+)?){{2,}})\s*\+?\s*(?:\.\.\.|…)"
_GIVEN = rf"(?:the\s+)?(?:infinite\s+)?{_KIND}\s*:?\s*(?:that\s+(?:begins|starts)\s+(?:with\s+)?)?(?:{_LIST}|{_SERIES})\s*"
_NTH = re.compile(rf"\b(?P<n>\d+)(?:st|nd|rd|th)\s+term\s+(?:of|in)\s+{_GIVEN}[.?]?\s*$", re.I)
_SUM_FIRST = re.compile(rf"\bsum\s+of\s+(?:the\s+)?first\s+(?P<n>\d+)\s+terms\s+(?:of|in)\s+{_GIVEN}[.?]?\s*$", re.I)
_SUM_ALL = re.compile(rf"\bsum\s+of\s+(?:all\s+(?:the\s+)?terms\s+(?:of|in)\s+)?(?=(?:the\s+)?infinite){_GIVEN}[.?]?\s*$", re.I)


def _terms(m: re.Match) -> list[sp.Expr]:
    text = m.group("list")
    parts = text.split(",") if text else re.findall(r"[+-]?\s*\d+(?:\.\d+)?(?:/\d+)?", m.group("series"))
    return [sp.Rational(p.replace(" ", "").lstrip("+")) for p in parts]


def _sequence(q: str) -> Problem | None:
    found = next(((name, m) for name, p in (("nth", _NTH), ("sum", _SUM_FIRST), ("all", _SUM_ALL)) if (m := p.search(q))), None)
    if found is None:
        return None
    name, m = found
    terms, kind = _terms(m), m.group("kind").lower()
    a = terms[0]
    if kind == "arithmetic":
        step = terms[1] - a
        if any(y - x != step for x, y in pairwise(terms)):
            raise _Abstain("the listed terms are not an arithmetic sequence")
    else:
        if 0 in terms:
            raise _Abstain("a zero term")
        step = terms[1] / a
        if any(y / x != step for x, y in pairwise(terms)):
            raise _Abstain("the listed terms are not a geometric sequence")
    shown = ", ".join(pretty(t) for t in terms)
    if name == "all":
        if kind != "geometric" or not abs(step) < 1:
            raise _Abstain("the series does not converge")
        value, goal = a / (1 - step), f"sum of the infinite geometric series {shown}, ..."
    else:
        n = int(m.group("n"))
        if not 1 <= n <= (MAX_TERMS if kind == "arithmetic" else 200):
            raise _Abstain("number of terms out of range")
        if name == "nth":
            value = a + (n - 1) * step if kind == "arithmetic" else a * step ** (n - 1)
            goal = f"term number {n} of the {kind} sequence {shown}, ..."
        else:
            value = n * (2 * a + (n - 1) * step) / 2 if kind == "arithmetic" else a * n if step == 1 else a * (1 - step**n) / (1 - step)
            goal = f"sum of the first {n} terms of the {kind} sequence {shown}, ..."
    return _checked(q, [m.group(0)], set(), sp.Rational(value), goal)


# ---------------------------------------------------------------------------
# Number bases
# ---------------------------------------------------------------------------

_BASE_NAMES = {"binary": 2, "octal": 8, "decimal": 10, "hexadecimal": 16, "hex": 16}
_BASE = r"(?:base[- ]\s*(?P<{0}n>\d+|two|three|four|five|six|seven|eight|nine|ten|twelve|sixteen)|(?P<{0}w>binary|octal|decimal|hexadecimal|hex))"
_NUMERAL = r"(?P<num>[0-9A-F]*\d[0-9A-F]*|[A-F]{2,})(?:_\s*[{(]?\s*(?P<sub>\d+)\s*[)}]?)?"
_TO = _BASE.format("to")
_FROM = _BASE.format("fr")
_CONVERT = re.compile(
    r"\b(?:convert|change|write|express|rewrite)\s+(?:the\s+)?(?:(?P<pre>binary|octal|decimal|hexadecimal|base[- ]\d+)\s+)?(?:number\s+|numeral\s+|integer\s+)?"
    + _NUMERAL + rf"\s*(?:,?\s*\(?\s*(?:(?:from|in|which\s+is\s+in|given\s+in)\s+)?{_FROM}\s*\)?\s*,?)?\s*"
    r"(?:to|into|in|as)\s+(?:a\s+)?" + _TO + r"(?:\s+(?:number|numeral|notation|form))?" + _END, re.I)
_WHAT_IS = re.compile(
    r"\bwhat\s+is\s+(?:the\s+)?(?:(?P<pre>binary|octal|decimal|hexadecimal)\s+)?(?:number\s+)?" + _NUMERAL
    + rf"\s*(?:\(\s*(?:in\s+)?{_FROM}\s*\)\s*)?\s*(?:written\s+|expressed\s+)?in\s+" + _TO + _END, re.I)
_BASE_NUMBER = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
                "twelve": 12, "sixteen": 16}


@dataclass(frozen=True)
class BaseTask:
    digits: str  # the number in the target base
    base: int
    value: int


def to_base(n: int, base: int) -> str:
    out = ""
    while n:
        n, r = divmod(n, base)
        out = DIGITS[r] + out
    return out or "0"


def _named_base(text: str | None) -> int | None:
    if not text:
        return None
    return int(text[5:]) if text.lower().startswith("base") else _BASE_NAMES[text.lower()]


def _base_of(m: re.Match, side: str) -> int | None:
    text = m.group(side + "n")
    if text:
        return _BASE_NUMBER.get(text.lower()) or int(text)
    return _BASE_NAMES[m.group(side + "w").lower()] if m.group(side + "w") else None


def _base_conversion(q: str) -> Problem | None:
    m = _CONVERT.search(q) or _WHAT_IS.search(q)
    if not m:
        return None
    stated = {b for b in (_base_of(m, "fr"), int(m.group("sub")) if m.group("sub") else None,
                          _named_base(m.group("pre"))) if b}
    if len(stated) > 1:
        raise _Abstain("two different bases for one number")
    source, target = (stated.pop() if stated else 10), _base_of(m, "to")
    if not (2 <= source <= 36 and 2 <= target <= 36):
        raise _Abstain("base out of range")
    text = m.group("num").upper()
    if len(text) > 60 or any(DIGITS.index(c) >= source for c in text):
        raise _Abstain("a digit that does not exist in this base")
    if source == target or not _leftover_ok(q, [m.group(0)], set()):
        raise _Abstain("question has conditions the verifier does not model")
    value = int(text, source)
    digits = to_base(value, target)
    goal = f"base-{target} form of {text}" + (f" (base {source})" if source != 10 else "")
    return Problem("value", raw=q, expr=sp.Integer(value), goal=goal, payload=BaseTask(digits, target, value))


# ---------------------------------------------------------------------------
# A trigonometric value from another one and the quadrant
# ---------------------------------------------------------------------------

_ANGLE = r"(?:theta|alpha|beta|phi|[A-Za-z])"
_FN = r"(?:sin|cos|tan|sec|csc|cot)"
_ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "1st": 1, "2nd": 2, "3rd": 3, "4th": 4, "i": 1, "ii": 2, "iii": 3, "iv": 4,
             "1": 1, "2": 2, "3": 3, "4": 4}
_GIVEN_TRIG = re.compile(
    rf"\b(?:if|given(?:\s+that)?|suppose(?:\s+that)?|let)\s+(?P<f>{_FN})\s*\(?\s*(?P<v>{_ANGLE})\s*\)?\s*=\s*(?P<val>[^=,]+?)"
    rf"\s*(?:,\s*|\s+)(?:(?:and|with|where)\s+)?"
    rf"(?:(?:the\s+)?(?:angle\s+)?(?P<v2>{_ANGLE})\s+(?:is\s+|lies\s+|lying\s+|terminates\s+)?(?:an?\s+)?"
    rf"(?:(?P<acute>acute|obtuse)(?:\s+angle)?|(?:in\s+)?(?:the\s+)?(?:(?P<ord>first|second|third|fourth|1st|2nd|3rd|4th)\s+quadrant|quadrant\s+(?P<rom>I{{1,3}}|IV|[1-4])))\s*[,.]?\s*)?"
    rf"(?:then\s+)?(?:find|what\s+is|determine|compute|calculate|evaluate)\s+(?:the\s+)?(?:exact\s+)?(?:value\s+of\s+)?(?P<goal>[^?]+?)\s*[?.]?\s*$",
    re.I,
)


def _trig_from_quadrant(q: str) -> Problem | None:
    m = _GIVEN_TRIG.search(q)
    if not m or not re.search(_FN, m.group("goal")):
        return None
    if q[: m.start()].strip():
        raise _Abstain("question has conditions the verifier does not model")
    name = m.group("v")
    if m.group("v2") and m.group("v2") != name:
        raise _Abstain("the quadrant is about another angle")
    var = sp.Symbol(name)
    try:
        given, goal = parse_math(_strip(m.group("val"))), parse_math(_strip(m.group("goal")), {name})
    except MathParseError as exc:
        raise _Abstain(str(exc)) from exc
    if given.free_symbols or goal.free_symbols != {var}:
        raise _Abstain("not one angle and one value")
    s, c = sp.symbols("s c", real=True)
    ratio = {"sin": s, "cos": c, "tan": s / c, "sec": 1 / c, "csc": 1 / s, "cot": c / s}
    # sin and cos up to sign from the given ratio
    f = m.group("f").lower()
    if given == 0 or not given.is_real:
        raise _Abstain("the angle is on an axis")
    if f in ("sin", "csc"):
        sin = given if f == "sin" else 1 / given
        pairs = [(sin, sign * sp.sqrt(1 - sin**2)) for sign in (1, -1)]
    elif f in ("cos", "sec"):
        cos = given if f == "cos" else 1 / given
        pairs = [(sign * sp.sqrt(1 - cos**2), cos) for sign in (1, -1)]
    else:
        tan = given if f == "tan" else 1 / given
        cos = 1 / sp.sqrt(1 + tan**2)
        pairs = [(sign * tan * cos, sign * cos) for sign in (1, -1)]
    pairs = [(sp.radsimp(sp.sqrtdenest(sp.simplify(x))), sp.radsimp(sp.sqrtdenest(sp.simplify(y)))) for x, y in pairs]
    if any(not (x.is_real and y.is_real) or x == 0 or y == 0 for x, y in pairs):
        raise _Abstain("no such angle, or an angle on an axis")
    if m.group("acute") or m.group("ord") or m.group("rom"):
        quadrant = ({"acute": 1, "obtuse": 2}[m.group("acute").lower()] if m.group("acute")
                    else _ORDINALS[(m.group("ord") or m.group("rom")).lower()])
        signs = {1: (1, 1), 2: (1, -1), 3: (-1, -1), 4: (-1, 1)}[quadrant]
        pairs = [(x, y) for x, y in pairs if (sp.sign(x), sp.sign(y)) == signs]
        if not pairs:
            raise _Abstain("the given value has the wrong sign for its quadrant")
    expanded = sp.expand_trig(goal)
    for g, r in ((sp.sin, s), (sp.cos, c), (sp.tan, ratio["tan"]), (sp.sec, ratio["sec"]), (sp.csc, ratio["csc"]), (sp.cot, ratio["cot"])):
        expanded = expanded.subs(g(var), r)
    if var in expanded.free_symbols:
        raise _Abstain("goal is not a function of whole multiples of the angle")
    values = {sp.radsimp(sp.simplify(expanded.subs({s: x, c: y}))) for x, y in pairs}
    if len(values) != 1:
        raise _Abstain("the value depends on the quadrant, which the question does not give")
    value = values.pop()
    x, y = pairs[0]
    direct = to_complex(goal.subs(var, sp.Float(sp.atan2(x, y).evalf(30), 30)))
    if to_complex(value) is None or direct is None or abs(direct - to_complex(value)) > 1e-9 * max(1.0, abs(direct)):
        raise _Abstain("the value is undefined or could not be confirmed numerically")
    return Problem("value", raw=q, expr=value, goal=f"value of {pretty(goal)} given {m.group('f')}({name}) = {pretty(given)}", target=goal)


# ---------------------------------------------------------------------------
# Words of k letters from the letters of a word
# ---------------------------------------------------------------------------

_K_LETTERS = re.compile(
    r"\bhow\s+many\s+(?:different\s+|distinct\s+)?(?P<k>" + _N + r")[- ]letter\s+(?:different\s+|distinct\s+)?"
    r"(?:words|codes|strings|arrangements|sequences|passwords|permutations)\s+(?:can\s+(?:be|you|we)\s+(?:made|formed|created|make|form|create)|are\s+there)\s+"
    r"(?:from|using|with|out\s+of)\s+(?:the\s+)?letters\s+(?:of|in)\s+(?:the\s+word\s+)?[\"“']?(?P<word>[A-Za-z]{2,20})[\"”']?" + _END, re.I)


def _letters_of_word(q: str) -> Problem | None:
    m = _K_LETTERS.search(q)
    if not m:
        return None
    word, k = m.group("word").upper(), _count_of(m.group("k"))
    if not 1 <= k <= len(word):
        raise _Abstain("more letters than the word has")
    ways = [sp.Integer(1)] + [sp.Integer(0)] * k  # exponential generating function, up to x^k
    for count in Counter(word).values():
        ways = [sum(ways[i - j] / factorial(j) for j in range(min(i, count) + 1)) for i in range(k + 1)]
    return _checked(q, [m.group(0)], set(), sp.Integer(ways[k] * factorial(k)),
                    f"number of {k}-letter arrangements of letters of {word}")


PARSERS = (_integer_range, _sequence, _base_conversion, _trig_from_quadrant, _letters_of_word)

__all__ = ["PARSERS", "BaseTask", "to_base"]
