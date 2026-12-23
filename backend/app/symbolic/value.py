"""Questions whose answer is one exact number computed from the question: ``value`` problems.

The other problem kinds solve or transform what the question states. Many questions instead ask for a
number *derived* from it:

- number theory: "the greatest common factor of 180 and 168", "the remainder when 2^2005 is divided by
  7", "the units digit of 16^17 * 17^18", "the largest prime factor of 7,999,999,999", "how many
  positive divisors does 6! have"
- goals on equations and systems: "the sum of the solutions of (x+3)^2 = 121", "the positive
  difference between the solutions", "how many different values of x", "If 3x + 7 = 22, what is
  2x - 1?", "what is the product of x and y?"
- function evaluation: "Let f(x) = 2^x. Find sqrt(f(f(f(f(1)))))."
- extreme values: "the maximum value of 4(x + 7)(2 - x) over all real numbers x"
- counting, in the plain textbook forms: arrangements of the letters of a word, n people in a row or
  around a table (rotations equivalent), a committee of k from n, k distinct offices from n people
- sums over ranges, sequences, number bases, trigonometric values from a quadrant: see ``school.py``
- integer conditions on an inequality or a system of them: "the smallest integer x such that
  3x - 5 > 10", "how many integers satisfy |x - 2| < 4", "the sum of all integers satisfying ..."

Each value is computed exactly and the tutor's final number is compared with it. The scope rule of
``problem.py`` applies: a question is claimed only when every prose word belongs to the pattern that was
recognised, so "the sum of the *positive* solutions" is never read as "the sum of the solutions". When
a reading is ambiguous (a sum of roots that might count multiplicity or complex roots) the question is
not claimed.
"""

from __future__ import annotations

import math
import re

import sympy as sp

from backend.app.symbolic.equivalence import pretty, solve_equation, tidy_math, to_complex
from backend.app.symbolic.extract import extract_math_spans
from backend.app.symbolic.parser import MathParseError, parse_math, parse_relation, prepare
from backend.app.symbolic.problem import _INEQUALITY_SPLIT, Problem, inequality_relations

MAX_FACTOR = 10**18  # largest integer that is factored (divisors, prime factors)
MAX_EXACT_BITS = 4000  # exact integer arithmetic beyond ~1200 digits is refused
MAX_EXPONENT = 10**18
MAX_FACTORIAL = 10**5


class _Abstain(Exception):
    """The question matched a pattern but cannot be decided safely."""


# ---------------------------------------------------------------------------
# Integer expressions (number theory): a small recursive-descent evaluator, no eval
# ---------------------------------------------------------------------------
# The general parser caps exponents at 200 so that SymPy is never asked for 9^9^9. Number theory
# routinely asks about 2011^2011 mod 1000, which needs modular exponentiation instead. This evaluator
# reads integers (decimal or base-b literals such as 120301232_4), + - * ^, brackets and factorial(n),
# and evaluates either exactly (with a size cap) or modulo m.

_INT_TOKEN = re.compile(
    r"\s*(?:(?P<num>\d+)(?:_\{?\(?(?P<base>\d+)\)?\}?)?|(?P<fact>factorial)|(?P<op>[-+*^()]))"
)


def _tokens(text: str) -> list[tuple[str, object]]:
    out: list[tuple[str, object]] = []
    pos = 0
    text = text.strip()
    while pos < len(text):
        m = _INT_TOKEN.match(text, pos)
        if not m or m.end() == pos:
            raise _Abstain(f"not an integer expression: {text[pos:pos + 12]!r}")
        if m.group("num") is not None:
            digits, base = m.group("num"), m.group("base")
            b = int(base) if base else 10
            if not 2 <= b <= 36 or any(int(d) >= b for d in digits):
                raise _Abstain("invalid base literal")
            out.append(("num", int(digits, b)))
        elif m.group("fact"):
            out.append(("fact", None))
        else:
            out.append(("op", m.group("op")))
        pos = m.end()
    return out


class _IntParser:
    def __init__(self, text: str):
        self.toks = _tokens(text)
        self.i = 0

    def peek(self):
        return self.toks[self.i] if self.i < len(self.toks) else ("end", None)

    def take(self, op: str) -> bool:
        if self.peek() == ("op", op):
            self.i += 1
            return True
        return False

    def parse(self):
        node = self.expr()
        if self.i != len(self.toks):
            raise _Abstain("trailing tokens")
        return node

    def expr(self):
        node = self.term()
        while True:
            if self.take("+"):
                node = ("add", node, self.term())
            elif self.take("-"):
                node = ("sub", node, self.term())
            else:
                return node

    def term(self):
        node = self.unary()
        while True:
            if self.take("*"):
                node = ("mul", node, self.unary())
            elif self.peek() == ("op", "(") or self.peek()[0] in ("num", "fact"):
                node = ("mul", node, self.unary())  # 2(3 + 4), (2)(3)
            else:
                return node

    def unary(self):
        if self.take("-"):
            return ("neg", self.unary())
        if self.take("+"):
            return self.unary()
        return self.power()

    def power(self):
        base = self.atom()
        if self.take("^"):
            return ("pow", base, self.unary())  # right-associative: 2^3^2 = 2^9
        return base

    def atom(self):
        kind, val = self.peek()
        if kind == "num":
            self.i += 1
            return ("num", val)
        if kind == "fact":
            self.i += 1
            if not self.take("("):
                raise _Abstain("factorial without brackets")
            arg = self.expr()
            if not self.take(")"):
                raise _Abstain("unbalanced brackets")
            return ("fact", arg)
        if self.take("("):
            node = self.expr()
            if not self.take(")"):
                raise _Abstain("unbalanced brackets")
            return node
        raise _Abstain("unexpected token")


def _check_size(v: int) -> int:
    if abs(v).bit_length() > MAX_EXACT_BITS:
        raise _Abstain("integer too large to evaluate exactly")
    return v


def _eval_int(node, modulus: int | None) -> int:
    kind = node[0]
    if kind == "num":
        return node[1] % modulus if modulus else node[1]
    if kind == "neg":
        v = -_eval_int(node[1], modulus)
        return v % modulus if modulus else v
    if kind in ("add", "sub", "mul"):
        a, b = _eval_int(node[1], modulus), _eval_int(node[2], modulus)
        v = a + b if kind == "add" else a - b if kind == "sub" else a * b
        return v % modulus if modulus else _check_size(v)
    if kind == "pow":
        exponent = _eval_int(node[2], None)
        if exponent < 0 or exponent > MAX_EXPONENT:
            raise _Abstain("exponent out of range")
        base = _eval_int(node[1], modulus)
        if modulus:
            return pow(base, exponent, modulus)
        if base not in (0, 1, -1) and abs(base).bit_length() * exponent > MAX_EXACT_BITS:
            raise _Abstain("power too large to evaluate exactly")
        return base**exponent
    if kind == "fact":
        n = _eval_int(node[1], None)
        if n < 0 or n > MAX_FACTORIAL:
            raise _Abstain("factorial out of range")
        if modulus:
            if n >= modulus:
                return 0
            out = 1
            for k in range(2, n + 1):
                out = out * k % modulus
            return out
        return _check_size(math.factorial(n)) if n <= 2000 else _check_size(10**MAX_EXACT_BITS)
    raise _Abstain("unknown node")


_NUMBER_PREFIX = re.compile(r"^\s*(?:the\s+)?(?:base[- ](?P<b>\d+)\s+)?(?:number|integer|numeral)\s+", re.I)


def int_value(text: str, modulus: int | None = None) -> int:
    """Value of an integer expression written in the question, exactly or modulo ``modulus``."""
    text = text.strip().rstrip(".?!,;:").strip()
    prefix = _NUMBER_PREFIX.match(text)
    if prefix:
        text = text[prefix.end() :]
        if prefix.group("b") and "_" not in text and re.fullmatch(r"\d+", text.strip()):
            text = f"{text.strip()}_{prefix.group('b')}"
    if not text or re.search(r"[A-Za-z]", text.replace("factorial", "")):
        raise _Abstain("not an integer expression")
    return _eval_int(_IntParser(text).parse(), modulus)


# ---------------------------------------------------------------------------
# Scope: leftover words after the recognised pattern is removed
# ---------------------------------------------------------------------------

_INSTRUCTIONS = re.compile(
    r"\b(?:express|give|write|enter)\s+(?:your\s+)?answer\s+(?:in\s+base\s+10|as\s+an?\s+(?:integer|whole\s+number|"
    r"common\s+fraction|fraction|decimal)|in\s+simplest\s+(?:radical\s+)?form)|\(\s*in\s+base\s+(?:10|ten)\s*\)|"
    r"\bin\s+base\s+(?:10|ten)\b",
    re.I,
)
_BASE_WORDS = {
    "the", "a", "an", "of", "find", "what", "is", "are", "compute", "calculate", "evaluate", "determine",
    "value", "please", "exact",
}


def _leftover_ok(q: str, consumed: list[str], allowed: set[str]) -> bool:
    """True if, after removing the recognised pieces, only allowed words (and punctuation) remain."""
    rest = q
    # Longest first: the goal "x + 6" must not be cut out of the equation "6x + 6 = 30".
    for piece in sorted(consumed, key=len, reverse=True):
        if piece:
            rest = rest.replace(piece, " ", 1)
    rest = _INSTRUCTIONS.sub(" ", rest)
    tokens = re.findall(r"[A-Za-z]+|\d+|[^\sA-Za-z\d.,?!:;()]", rest)
    words = _BASE_WORDS | allowed
    return all(t.lower() in words for t in tokens)


def _value_problem(q: str, value: sp.Expr, goal: str, variables=(), equations=(), target=None) -> Problem:
    if value.free_symbols or to_complex(value) is None:
        raise _Abstain("the value is not a single number")
    c = to_complex(value)
    if c is not None and abs(c.imag) > 1e-12:
        raise _Abstain("the value is not real")
    return Problem("value", raw=q, expr=sp.nsimplify(value) if value.is_Float else value, goal=goal,
                   variables=tuple(variables), equations=tuple(equations), target=target)


# ---------------------------------------------------------------------------
# Number theory
# ---------------------------------------------------------------------------

_END = r"\s*(?:[?.](?=\s|$)|$)"
_GCD = re.compile(
    r"\b(?:(?:greatest|highest|largest)\s+common\s+(?:divisor|factor)|g\.?c\.?[df]\.?|h\.?c\.?f\.?)(?:\s*\([A-Za-z]+\))?"
    r"\s+of\s+(?P<args>.+?)" + _END,
    re.I,
)
_LCM = re.compile(
    r"\b(?:(?:least|lowest|smallest)\s+common\s+multiple|l\.?c\.?m\.?)(?:\s*\([A-Za-z]+\))?\s+of\s+(?P<args>.+?)" + _END,
    re.I,
)
_REMAINDER = re.compile(
    r"\bremainder\s+(?:when|if|of|upon|on|after)\s+(?:dividing\s+)?(?P<a>.+?)\s+(?:is\s+)?divided\s+by\s+(?P<b>.+?)" + _END
    + r"|\bremainder\s+(?:when|upon|on|after)\s+dividing\s+(?P<a2>.+?)\s+by\s+(?P<b2>.+?)" + _END
    + r"|(?<![A-Za-z])(?P<a3>[\d^()*+\-\s]+?)\s+(?:mod|modulo)\s+(?P<b3>\d+)" + _END,
    re.I,
)
_DIGIT = re.compile(
    r"\b(?:(?P<which>units|unit|ones|tens|hundreds|thousands|last|rightmost)\s+digit|last\s+(?P<k>two|three|2|3)\s+digits)"
    r"\s+(?:of|in)\s+(?P<a>.+?)" + _END,
    re.I,
)
_PRIME_FACTOR = re.compile(
    r"\b(?P<which>largest|greatest|biggest|smallest|least)\s+prime\s+(?:factor|divisor)\s+of\s+(?P<a>.+?)" + _END,
    re.I,
)
_PRIME_SUM = re.compile(
    r"\bsum\s+of\s+(?:all\s+)?(?:the\s+)?(?P<distinct>distinct|different|unique)\s+prime\s+(?:factors|divisors)\s+of\s+(?P<a>.+?)" + _END,
    re.I,
)
_DIVISOR_COUNT = re.compile(
    r"\bhow\s+many\s+(?:positive\s+)?(?:integer\s+|whole[- ]number\s+)?(?P<prime>(?:distinct\s+|different\s+)?prime\s+)?"
    r"(?:divisors|factors)\s+does\s+(?P<a>.+?)\s+have" + _END
    + r"|\bnumber\s+of\s+(?:positive\s+)?(?:integer\s+)?(?P<prime2>(?:distinct\s+|different\s+)?prime\s+)?(?:divisors|factors)"
    r"\s+of\s+(?P<a2>.+?)" + _END,
    re.I,
)
_DIVISOR_SUM = re.compile(
    r"\bsum\s+of\s+(?:all\s+)?(?:the\s+)?(?P<proper>proper\s+)?(?:positive\s+)?(?:integer\s+)?(?:divisors|factors)\s+of\s+(?P<a>.+?)" + _END,
    re.I,
)


def _args(text: str) -> list[str]:
    parts = [p.strip() for p in re.split(r"\s*,\s*(?:and\s+)?|\s+and\s+", text) if p.strip()]
    if len(parts) < 2:
        raise _Abstain("needs two or more numbers")
    return parts


def _factor_target(text: str) -> int:
    n = int_value(text)
    if n < 2 or n > MAX_FACTOR:
        raise _Abstain("number out of range for factoring")
    return n


def _number_theory(q: str) -> Problem | None:
    allowed = {"there", "does", "do", "have", "has", "positive", "integer", "in"}
    if m := _GCD.search(q):
        nums = [int_value(a) for a in _args(m.group("args"))]
        if any(n == 0 for n in nums):
            raise _Abstain("gcd with zero")
        value = math.gcd(*nums)
        goal = "greatest common divisor of " + ", ".join(a for a in _args(m.group("args")))
        return _checked(q, [m.group(0)], allowed, sp.Integer(value), goal)
    if m := _LCM.search(q):
        nums = [int_value(a) for a in _args(m.group("args"))]
        if any(n <= 0 for n in nums):
            raise _Abstain("lcm needs positive integers")
        value = math.lcm(*nums)
        goal = "least common multiple of " + ", ".join(_args(m.group("args")))
        return _checked(q, [m.group(0)], allowed, sp.Integer(value), goal)
    if m := _REMAINDER.search(q):
        a = m.group("a") or m.group("a2") or m.group("a3")
        b = m.group("b") or m.group("b2") or m.group("b3")
        return _checked(q, [m.group(0)], allowed, *_remainder(a, b))
    if m := _DIGIT.search(q):
        k_word = m.group("k")
        if k_word:
            k = {"two": 2, "2": 2, "three": 3, "3": 3}[k_word.lower()]
            value = int_value(m.group("a"), 10**k)
            goal = f"last {k} digits of {m.group('a').strip()}"
        else:
            place = {"units": 0, "unit": 0, "ones": 0, "last": 0, "rightmost": 0, "tens": 1, "hundreds": 2, "thousands": 3}
            p = place[m.group("which").lower()]
            n = int_value(m.group("a"), 10 ** (p + 1))
            value = n // 10**p
            goal = f"{m.group('which').lower()} digit of {m.group('a').strip()}"
        return _checked(q, [m.group(0)], allowed, sp.Integer(value), goal)
    if m := _PRIME_FACTOR.search(q):
        primes = sorted(sp.factorint(_factor_target(m.group("a"))))
        largest = m.group("which").lower() in ("largest", "greatest", "biggest")
        value = primes[-1] if largest else primes[0]
        goal = f"{m.group('which').lower()} prime factor of {m.group('a').strip()}"
        return _checked(q, [m.group(0)], allowed, sp.Integer(value), goal)
    if m := _PRIME_SUM.search(q):
        value = sum(sp.factorint(_factor_target(m.group("a"))))
        return _checked(q, [m.group(0)], allowed, sp.Integer(value), f"sum of the distinct prime factors of {m.group('a').strip()}")
    if m := _DIVISOR_COUNT.search(q):
        a = m.group("a") or m.group("a2")
        prime = m.group("prime") or m.group("prime2")
        n = _factor_target(a)
        factors = sp.factorint(n)
        if prime:
            if not re.search(r"distinct|different", prime, re.I) and any(e > 1 for e in factors.values()):
                raise _Abstain("prime factors counted with or without multiplicity")
            value, goal = len(factors), f"number of distinct prime factors of {a.strip()}"
        else:
            value, goal = int(sp.divisor_count(n)), f"number of positive divisors of {a.strip()}"
        return _checked(q, [m.group(0)], allowed, sp.Integer(value), goal)
    if m := _DIVISOR_SUM.search(q):
        n = _factor_target(m.group("a"))
        value = int(sp.divisor_sigma(n)) - (n if m.group("proper") else 0)
        noun = "proper divisors" if m.group("proper") else "positive divisors"
        return _checked(q, [m.group(0)], allowed, sp.Integer(value), f"sum of the {noun} of {m.group('a').strip()}")
    return None


def _remainder(a: str, b: str) -> tuple[sp.Expr, str]:
    """Remainder of integers, or of a polynomial divided by a linear polynomial (a number)."""
    prefix = _NUMBER_PREFIX.match(a)  # "the base 4 number 120301232_4"
    a_digits = a[prefix.end() :] if prefix else a
    if not re.search(r"[A-Za-z]", a_digits.replace("factorial", "")) and not re.search(r"[A-Za-z]", b):
        m = int_value(b)
        if m <= 0:
            raise _Abstain("divisor must be a positive integer")
        return sp.Integer(int_value(a, m)), f"remainder when {a.strip()} is divided by {b.strip()}"
    try:
        num, den = parse_math(_strip(a)), parse_math(_strip(b))
    except MathParseError as exc:
        raise _Abstain(str(exc)) from exc
    symbols = num.free_symbols | den.free_symbols
    if len(symbols) != 1:
        raise _Abstain("polynomial remainder needs one variable")
    var = next(iter(symbols))
    if var not in num.free_symbols or not (num.is_polynomial(var) and den.is_polynomial(var)) or sp.degree(den, var) != 1:
        raise _Abstain("only division by a linear polynomial gives a number")
    value = sp.rem(sp.expand(num), sp.expand(den), var)
    return sp.nsimplify(value), f"remainder when {pretty(num)} is divided by {pretty(den)}"


def _strip(text: str) -> str:
    return text.strip().rstrip(".?!,;:").strip()


def _checked(q: str, consumed: list[str], allowed: set[str], value: sp.Expr, goal: str, **kw) -> Problem:
    if not _leftover_ok(q, consumed, allowed):
        raise _Abstain("question has conditions the verifier does not model")
    return _value_problem(q, value, goal, **kw)


# ---------------------------------------------------------------------------
# Counting
# ---------------------------------------------------------------------------
# Only the plain textbook forms. Real counting questions usually add a condition (adjacent seats,
# reflections, "at least one teacher"); the scope gate leaves any such word unclaimed.

_NUMBER_WORDS = {
    w: i
    for i, w in enumerate(["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
                           "eleven", "twelve", "thirteen", "fourteen", "fifteen"])
}
_N = r"(?:\d+|" + "|".join(_NUMBER_WORDS) + r")"
_HOW_MANY = r"(?:in\s+how\s+many\s+(?:different\s+|distinct\s+)?ways|how\s+many\s+(?:different\s+|distinct\s+)?ways|(?:find|determine|compute|what\s+is)\s+the\s+number\s+of\s+(?:different\s+|distinct\s+)?ways)"
_LETTERS = re.compile(
    _HOW_MANY + r"\s+(?:are\s+there\s+to|can\s+(?:we|you|i|one)|to)?\s*(?:re)?arrange\s+the\s+letters\s+(?:of|in)\s+(?:the\s+word\s+)?"
    r"[\"“']?(?P<word>[A-Za-z]{2,30})[\"”']?" + _END
    + r"|how\s+many\s+(?:different\s+|distinct\s+)?(?:re)?arrangements\s+(?:of\s+the\s+letters\s+)?(?:of|in)\s+(?:the\s+word\s+)?"
    r"[\"“']?(?P<word2>[A-Za-z]{2,30})[\"”']?\s+(?:are\s+there|can\s+be\s+(?:made|formed))?" + _END,
    re.I,
)
# Plural nouns that name distinct individuals; any other noun needs "different" / "distinct".
_PEOPLE = r"(?:people|persons|students|children|kids|friends|boys|girls|men|women|players|members|guests|athletes|runners|delegates|dancers)"
_SEATED = r"(?:be\s+(?:seated|arranged|lined\s+up|placed|ordered)|sit|stand|line\s+up)"
_ROW = re.compile(
    _HOW_MANY + r"\s+(?:can|are\s+there\s+for)\s+(?P<n>" + _N + r")\s+(?:(?:different|distinct)\s+(?P<noun>[a-z]+)|" + _PEOPLE + r")"
    r"\s+(?:to\s+)?" + _SEATED + r"\s+(?:in\s+a\s+(?:row|line)|on\s+a\s+shelf)(?:\s+of\s+(?P<chairs>" + _N + r")\s+(?:chairs|seats|places))?" + _END,
    re.I,
)
_CIRCLE = re.compile(
    _HOW_MANY + r"\s+(?:can|are\s+there\s+for)\s+(?P<n>" + _N + r")\s+(?:(?:different|distinct)\s+)?" + _PEOPLE
    + r"\s+(?:to\s+)?" + _SEATED + r"\s+(?:around|at)\s+a\s+(?:round|circular)\s+table"
    r"(?:\s+with\s+(?P<chairs>" + _N + r")\s+(?:chairs|seats|places))?(?:" + _END + r"|(?=\s*\(|\s+if\b))",
    re.I,
)
_ROTATIONS = re.compile(
    r"\(?\s*(?:two\s+seatings\s+are\s+(?:considered\s+)?(?:the\s+same|equivalent|identical)\s+if\s+one\s+(?:can\s+be\s+rotated\s+to\s+form|is\s+a\s+rotation\s+of)\s+the\s+other"
    r"|(?:if\s+)?(?:seatings\s+that\s+are\s+)?rotations\s+(?:of\s+(?:each\s+other|one\s+another)\s+)?are\s+(?:considered|treated\s+as)\s+(?:the\s+same|equivalent|identical)"
    r"|(?:if\s+)?rotations\s+are\s+not\s+(?:considered|treated\s+as)\s+(?:different|distinct))\s*\)?" + _END,
    re.I,
)
_COMMITTEE = re.compile(
    _HOW_MANY + r"\s+(?:can|are\s+there\s+to)\s+(?:(?:we|you|i|one)\s+)?(?:choose|select|pick|form)\s+(?:a\s+)?"
    r"(?:(?:committee|group|team|subcommittee)\s+of\s+)?(?P<k>" + _N + r")\s+(?:people|members|students|players|books|cards|objects)?\s*"
    r"(?:from|out\s+of)\s+(?:a\s+(?:group|class|club|team)\s+of\s+)?(?P<n>" + _N + r")(?:\s+(?:distinct\s+|different\s+)?(?:people|members|students|players|books|cards|objects))?" + _END
    + r"|" + _HOW_MANY + r"\s+can\s+a\s+(?:committee|group|team|subcommittee)\s+of\s+(?P<k2>" + _N + r")\s+(?:people\s+|members\s+|students\s+)?be\s+"
    r"(?:chosen|selected|formed)\s+(?:from|out\s+of)\s+(?:a\s+(?:group|class|club|team)\s+of\s+)?(?P<n2>" + _N + r")(?:\s+(?:people|members|students))?" + _END,
    re.I,
)
_ROLE = r"(?:president|vice[- ]president|secretary|treasurer|captain|vice[- ]captain)"
_OFFICERS = re.compile(
    _HOW_MANY + r"\s+can\s+(?:(?:we|you|i|one)\s+(?:choose|select|pick|elect)\s+)?(?P<roles>(?:an?\s+)?" + _ROLE
    + r"(?:\s*,\s*(?:and\s+)?(?:an?\s+)?" + _ROLE + r"|\s+and\s+(?:an?\s+)?" + _ROLE + r")+)"
    r"\s+(?:be\s+(?:chosen|selected|elected)\s+)?(?:from|out\s+of)\s+(?:a\s+(?:group|class|club|team)\s+of\s+)?(?P<n>" + _N + r")\s+"
    r"(?:people|members|students|players)(?:" + _END + r"|(?=\s*\(|\s+(?:if|assuming)\b))",
    re.I,
)
_ONE_OFFICE = re.compile(
    r"\(?\s*(?:assuming\s+(?:that\s+)?the\s+.+?\s+(?:cannot|can\s*not|can't)\s+be\s+the\s+same\s+person"
    r"|(?:if|assuming)\s+(?:that\s+)?no\s+(?:one|person|member)\s+can\s+(?:hold|serve\s+in)\s+more\s+than\s+one\s+(?:office|position|role))\s*\)?" + _END,
    re.I,
)
_COUNTING_WORDS = {"there", "are", "can", "be", "to", "we", "you", "i", "one", "in", "different", "distinct", "number",
                   "possible", "ways"}


def _count_of(text: str) -> int:
    n = _NUMBER_WORDS.get(text.lower()) if not text.isdigit() else int(text)
    if n is None or n > 1000:
        raise _Abstain("count out of range")
    return n


def _counting(q: str) -> Problem | None:
    if re.search(r"\b(?:reflect\w*|flip\w*|mirror\w*|identical|indistinguishable|adjacent|next\s+to|together|apart)\b", q, re.I):
        if re.search(_HOW_MANY, q, re.I):
            raise _Abstain("counting with a condition the verifier does not model")
        return None
    if m := _LETTERS.search(q):
        word = (m.group("word") or m.group("word2")).upper()
        counts = [word.count(c) for c in sorted(set(word))]
        value = sp.factorial(len(word))
        for c in counts:
            value /= sp.factorial(c)
        return _checked(q, [m.group(0)], _COUNTING_WORDS, sp.Integer(value), f"number of arrangements of the letters of {word}")
    if m := _CIRCLE.search(q):
        n = _count_of(m.group("n"))
        if m.group("chairs") and _count_of(m.group("chairs")) != n:
            raise _Abstain("more seats than people")
        r = _ROTATIONS.search(q)
        if not r:
            raise _Abstain("circular seating without saying whether rotations count")
        return _checked(q, [m.group(0), r.group(0)], _COUNTING_WORDS | {"two", "seatings"}, sp.factorial(n - 1),
                        f"number of seatings of {n} people around a table, rotations equivalent")
    if m := _ROW.search(q):
        n = _count_of(m.group("n"))
        if m.group("chairs") and _count_of(m.group("chairs")) != n:
            raise _Abstain("more seats than people")
        return _checked(q, [m.group(0)], _COUNTING_WORDS, sp.factorial(n), f"number of orderings of {n} distinct objects")
    if m := _OFFICERS.search(q):
        roles = [re.sub(r"[- ]", "-", r.lower()) for r in re.findall(_ROLE, m.group("roles"), re.I)]
        if len(set(roles)) != len(roles):
            raise _Abstain("repeated role")
        n, k = _count_of(m.group("n")), len(roles)
        consumed = [m.group(0)]
        if o := _ONE_OFFICE.search(q):
            consumed.append(o.group(0))
        if k > n:
            raise _Abstain("more roles than people")
        return _checked(q, consumed, _COUNTING_WORDS, sp.ff(n, k), f"number of ways to fill {k} distinct roles from {n} people")
    if m := _COMMITTEE.search(q):
        k = _count_of(m.group("k") or m.group("k2"))
        n = _count_of(m.group("n") or m.group("n2"))
        if k > n:
            raise _Abstain("choosing more than there are")
        return _checked(q, [m.group(0)], _COUNTING_WORDS, sp.binomial(n, k), f"number of ways to choose {k} of {n}")
    return None


# ---------------------------------------------------------------------------
# Function evaluation
# ---------------------------------------------------------------------------

_DEFINITION = re.compile(r"^\s*(?P<f>[a-zA-Z])\s*\(\s*(?P<x>[a-z])\s*\)\s*=\s*(?P<body>.+?)\s*$")
_FUNCTION_WORDS = {"let", "if", "given", "suppose", "define", "defined", "by", "function", "functions", "and",
                   "be", "then", "where", "that", "for", "all", "real", "x", "is", "the"}


def _function_value(q: str) -> Problem | None:
    spans = extract_math_spans(q)
    defs: dict[str, tuple[str, str]] = {}
    targets: list[str] = []
    for span in spans:
        m = _DEFINITION.match(span)
        if m and m.group("f") != m.group("x"):
            if m.group("f") in defs:
                raise _Abstain("function defined twice")
            defs[m.group("f")] = (m.group("x"), _strip(m.group("body")))
        elif not re.fullmatch(r"[A-Za-z]", span.strip()):
            targets.append(span)
    if not defs:
        return None
    if len(targets) != 1 or "=" in targets[0] or not re.search(rf"(?<![A-Za-z])[{''.join(defs)}]\s*\(", targets[0]):
        raise _Abstain("needs one expression that uses the defined functions")
    try:
        text = prepare(_strip(targets[0]))
        bodies = {f: (x, prepare(body, frozenset({x}))) for f, (x, body) in defs.items()}
    except MathParseError as exc:
        raise _Abstain(str(exc)) from exc
    call = re.compile(rf"(?<![A-Za-z])([{''.join(bodies)}])\s*\(")
    for _ in range(40):
        resolved = False
        for m in call.finditer(text):
            open_idx = m.end() - 1
            depth, close_idx = 0, -1
            for i in range(open_idx, len(text)):
                depth += text[i] == "("
                depth -= text[i] == ")"
                if depth == 0:
                    close_idx = i
                    break
            if close_idx == -1:
                raise _Abstain("unbalanced brackets")
            arg = text[open_idx + 1 : close_idx]
            if call.search(arg):
                continue  # resolve the innermost call first
            x, body = bodies[m.group(1)]
            body_at = re.sub(rf"(?<![A-Za-z]){x}(?![A-Za-z])", f"({arg})", body)
            text = text[: m.start()] + f"({body_at})" + text[close_idx + 1 :]
            resolved = True
            break
        if not resolved:
            break
    if call.search(text) or re.search(rf"(?<![A-Za-z])[{''.join(bodies)}](?![A-Za-z])", text):
        raise _Abstain("a defined function is used in a form that is not modelled")
    try:
        value = parse_math(text)
    except MathParseError as exc:
        raise _Abstain(str(exc)) from exc
    goal = f"value of {_strip(targets[0])}"
    return _checked(q, [*spans], _FUNCTION_WORDS, value, goal)


# ---------------------------------------------------------------------------
# Goals on equations and systems
# ---------------------------------------------------------------------------

_EQ_SIGN = re.compile(r"(?<![<>!=])=(?!=)")
_SOLS = (
    r"(?:(?P<real>real\s+)?(?P<noun>solutions?|roots?|zeros?|x-?values?)"
    r"|(?:real\s+)?values?\s+of\s+(?P<var>[a-z])\b(?!\s*[\^*/(]|\s*[-+]\s*[\w(]))"  # "value of x", not "value of x^3"
)
_AGGREGATES = [
    ("sum", re.compile(r"\bsum\s+of\s+(?:all\s+)?(?:the\s+)?(?:(?:two|possible|distinct|different)\s+)*" + _SOLS, re.I)),
    ("product", re.compile(r"\bproduct\s+of\s+(?:all\s+)?(?:the\s+)?(?:(?:two|possible|distinct|different)\s+)*" + _SOLS, re.I)),
    ("difference", re.compile(r"\b(?:positive\s+)?difference\s+(?:between|of)\s+(?:the\s+|these\s+)?(?:two\s+)?" + _SOLS, re.I)),
    ("count", re.compile(r"\b(?:how\s+many|(?:the\s+)?number\s+of)\s+(?:(?:distinct|different)\s+)?" + _SOLS, re.I)),
    ("max", re.compile(r"\b(?:largest|greatest|biggest|maximum|larger|greater)\s+(?:possible\s+)?" + _SOLS, re.I)),
    ("min", re.compile(r"\b(?:smallest|least|minimum|smaller|lesser)\s+(?:possible\s+)?" + _SOLS, re.I)),
    ("positive", re.compile(r"\bpositive\s+(?:integer\s+)?" + _SOLS, re.I)),
    ("negative", re.compile(r"\bnegative\s+(?:integer\s+)?" + _SOLS, re.I)),
    ("positive_integer", re.compile(r"\bpositive\s+integer\s+(?P<var>[a-z])\b(?=\s+(?:such\s+that|for\s+which|that\s+satisfies|satisfying))", re.I)),
]
_EXPR_EXTREME = re.compile(r"\b(?P<k>largest|greatest|biggest|maximum|smallest|least|minimum)\s+possible\s+value\s+of\s+", re.I)
_PAIR_GOAL = re.compile(r"\b(?P<op>sum|product)\s+of\s+(?P<a>[a-z])\s+and\s+(?P<b>[a-z])\b", re.I)
_EQUATION_WORDS = {"if", "given", "that", "suppose", "let", "such", "for", "which", "where", "when", "and", "then",
                   "equation", "equations", "solve", "satisfies", "satisfy", "satisfying", "both", "does", "do", "have",
                   "has", "there", "are", "is", "to", "the", "of", "real", "number", "numbers", "be", "following",
                   "system", "values", "value", "possible", "in", "terms", "quadratic", "two", "solutions", "roots"}


def _parse_equation_span(span: str) -> list[tuple[sp.Expr, sp.Expr]]:
    pair = re.fullmatch(r"\s*\(\s*([a-z](?:\s*,\s*[a-z])+)\s*\)\s*=\s*\((.+)\)\s*", span)
    if pair:
        names = [n.strip() for n in pair.group(1).split(",")]
        values = [v.strip() for v in pair.group(2).split(",")]
        if len(names) != len(values):
            raise _Abstain("tuple assignment with mismatched lengths")
        return [(sp.Symbol(n), parse_math(v)) for n, v in zip(names, values, strict=True)]
    if len(_EQ_SIGN.split(span)) != 2:
        raise _Abstain("chained equation")
    return [parse_relation(span)]


def _solutions(equations, unknowns, q: str, noun: str | None, picks_one: bool = False) -> list[dict[sp.Symbol, sp.Expr]]:
    """All real solutions as assignments; abstains when complex roots or multiplicity make a goal ambiguous.

    ``picks_one``: the goal selects one real solution (the largest, the positive one), so complex roots
    and multiplicity do not change it."""
    says_real = picks_one or bool(re.search(r"\breal\b", q, re.I))
    if len(unknowns) == 1 and len(equations) == 1:
        var = unknowns[0]
        lhs, rhs = equations[0]
        real = solve_equation(lhs, rhs, var)
        if real.kind != "finite" or not real.values:
            raise _Abstain("not a finite set of real solutions")
        expr = sp.together(lhs - rhs)
        num = sp.numer(expr)
        if num.is_polynomial(var):
            poly = sp.Poly(sp.expand(num), var)
            roots = sp.roots(poly)
            if sum(roots.values()) != poly.degree():
                raise _Abstain("roots not found in closed form")
            nonreal = any(to_complex(r) is None or abs(to_complex(r).imag) > 1e-12 for r in roots)
            if nonreal and not says_real:
                raise _Abstain("the equation also has complex roots")
            if not picks_one and noun and noun.lower().startswith("root") and any(m > 1 for m in roots.values()):
                raise _Abstain("repeated roots: counted with or without multiplicity")
        else:
            try:
                complex_set = sp.solveset(sp.Eq(lhs, rhs), var, domain=sp.S.Complexes)
            except Exception as exc:
                raise _Abstain("could not solve over the complex numbers") from exc
            if not isinstance(complex_set, sp.FiniteSet) or (len(complex_set) != len(real.values) and not says_real):
                raise _Abstain("the equation also has complex solutions")
        return [{var: v} for v in real.values]
    if len(unknowns) != len(equations) or len(unknowns) > 4:
        raise _Abstain("not as many equations as unknowns")
    try:
        sols = sp.solve([sp.Eq(lhs, rhs) for lhs, rhs in equations], list(unknowns), dict=True)
    except Exception as exc:
        raise _Abstain("could not solve the system") from exc
    if not sols or any(set(s) != set(unknowns) or any(v.free_symbols for v in s.values()) for s in sols):
        raise _Abstain("the system has no unique finite solution set")
    real_sols = [s for s in sols if all((c := to_complex(v)) is not None and abs(c.imag) < 1e-12 for v in s.values())]
    if len(real_sols) != len(sols) and not says_real:
        raise _Abstain("the system also has complex solutions")
    if not real_sols:
        raise _Abstain("no real solution")
    return real_sols


def _equation_goal(q: str) -> Problem | None:
    spans = extract_math_spans(q)
    eq_spans = [s for s in spans if _EQ_SIGN.search(s) and not re.search(r"[<>≤≥≠]", s)]
    if not eq_spans or any(_DEFINITION.match(s) for s in eq_spans):
        return None
    other = [s for s in spans if s not in eq_spans]
    try:
        equations = [e for s in eq_spans for e in _parse_equation_span(s)]
    except MathParseError as exc:
        raise _Abstain(str(exc)) from exc
    unknowns = tuple(sorted(set().union(*((lhs - rhs).free_symbols for lhs, rhs in equations)), key=lambda s: s.name))
    if not unknowns or sp.Symbol("i") in unknowns:
        raise _Abstain("no unknown, or complex numbers")
    eq_text = ", ".join(f"{pretty(lhs)} = {pretty(rhs)}" for lhs, rhs in equations)

    # 1. Aggregates over the solutions of one unknown ("the sum of the solutions").
    for name, pattern in _AGGREGATES:
        m = pattern.search(q)
        if not m:
            continue
        gd = m.groupdict()
        if len(unknowns) != 1:
            raise _Abstain("aggregate over the solutions of a system")
        var = unknowns[0]
        if gd.get("var") and gd["var"] != var.name:
            raise _Abstain("goal names another variable")
        noun = gd.get("noun")
        picks_one = name in ("max", "min", "positive", "negative", "positive_integer")
        sols = [s[var] for s in _solutions(equations, unknowns, q, noun, picks_one)]
        value = _aggregate(name, sols)
        if value is None:
            raise _Abstain(f"no unique {name} of the solutions")
        goal = {
            "sum": "sum of the solutions", "product": "product of the solutions",
            "difference": "positive difference between the solutions", "count": "number of real solutions",
            "max": "largest solution", "min": "smallest solution", "positive": "positive solution",
            "negative": "negative solution", "positive_integer": "positive integer solution",
        }[name]
        leftover_spans = [s for s in other if s.strip() != var.name]
        if leftover_spans:
            raise _Abstain("question has expressions besides the equation")
        variables = (var,) if name in ("max", "min", "positive", "negative", "positive_integer") else ()
        return _checked(q, [m.group(0), *eq_spans, *other], _EQUATION_WORDS, value, f"{goal} of {eq_text}",
                        variables=variables, equations=equations)

    # 2. An expression of the unknowns ("what is 2x - 1?", "the product of x and y").
    consumed: list[str] = []
    target: sp.Expr | None = None
    extreme = None
    if m := _PAIR_GOAL.search(q):
        a, b = sp.Symbol(m.group("a")), sp.Symbol(m.group("b"))
        target = a + b if m.group("op").lower() == "sum" else a * b
        consumed.append(m.group(0))
        other = [s for s in other if s.strip() not in (m.group("a"), m.group("b"))]
    else:
        if em := _EXPR_EXTREME.search(q):
            extreme = "max" if em.group("k").lower() in ("largest", "greatest", "biggest", "maximum") else "min"
            consumed.append(em.group(0))
        exprs = [s for s in other if not re.fullmatch(r"\s*[A-Za-z]\s*", s) or extreme]
        if len(exprs) != 1:
            return None
        try:
            target = parse_math(_strip(exprs[0]))
        except MathParseError as exc:
            raise _Abstain(str(exc)) from exc
        other = [s for s in other if s is not exprs[0]]
        consumed.append(exprs[0])
        if not re.search(r"\b(?:what|find|compute|calculate|evaluate|determine)\b", q, re.I):
            return None
    if any(not re.fullmatch(r"\s*[A-Za-z]\s*", s) for s in other):
        raise _Abstain("question has expressions besides the equations and the goal")
    if not target.free_symbols or not target.free_symbols <= set(unknowns):
        raise _Abstain("goal is not an expression of the unknowns")
    sols = _solutions(equations, unknowns, q, None, picks_one=extreme is not None)
    values = [sp.simplify(target.subs(s)) for s in sols]
    if extreme:
        value = _aggregate(extreme, values)
    else:
        value = values[0] if all(sp.simplify(v - values[0]) == 0 for v in values[1:]) else None
    if value is None:
        raise _Abstain("the expression takes several values")
    noun = ("largest possible value" if extreme == "max" else "smallest possible value") if extreme else "value"
    goal = f"{noun} of {pretty(target)} given {eq_text}"
    return _checked(q, [*consumed, *eq_spans, *other], _EQUATION_WORDS, value, goal, equations=equations, target=target)


def _aggregate(name: str, values: list[sp.Expr]) -> sp.Expr | None:
    if not values:
        return None
    numeric = [(v, float(sp.re(sp.N(v)))) for v in values]
    if name == "sum":
        return sp.nsimplify(sp.Add(*values))
    if name == "product":
        return sp.nsimplify(sp.Mul(*values))
    if name == "difference":
        return sp.Abs(values[0] - values[1]) if len(values) == 2 else None
    if name == "count":
        return sp.Integer(len(values))
    if name == "max":
        return max(numeric, key=lambda t: t[1])[0]
    if name == "min":
        return min(numeric, key=lambda t: t[1])[0]
    if name in ("positive", "negative"):
        picked = [v for v, f in numeric if (f > 0 if name == "positive" else f < 0)]
        return picked[0] if len(picked) == 1 else None
    if name == "positive_integer":
        picked = [v for v, f in numeric if f > 0 and v.is_integer]
        return picked[0] if len(picked) == 1 else None
    return None


# ---------------------------------------------------------------------------
# Extreme values of a one-variable expression
# ---------------------------------------------------------------------------

_EXTREME = re.compile(r"\b(?P<k>maximum|minimum|largest|greatest|smallest|least)\s+(?:possible\s+)?value\s+of\s+", re.I)
_REAL_DOMAIN = re.compile(
    r",?\s*(?:over|for|on)\s+all\s+real\s+(?:numbers\s+)?(?P<v1>[a-z])\b|,?\s*(?:for|over)\s+real\s+(?:numbers\s+)?(?P<v2>[a-z])\b"
    r"|,?\s*where\s+(?P<v3>[a-z])\s+is\s+(?:a\s+)?real(?:\s+number)?",
    re.I,
)
_DOMAIN_RELATION = re.compile(r",?\s*(?:for|where|when|with|on)\s+(?P<rel>[-\w.\s]*?[<>]=?[^,?]*?)(?=\s*[,?.](?:\s|$)|\s*$)", re.I)


def _extreme_value(q: str) -> Problem | None:
    m = _EXTREME.search(q)
    if not m or _EQ_SIGN.search(q):
        return None
    spans = [s for s in extract_math_spans(q[m.end() :]) if not re.fullmatch(r"\s*[A-Za-z]\s*", s)]
    if not spans or re.search(r"[<>]", spans[0]):
        raise _Abstain("no expression to optimise")
    try:
        f = parse_math(_strip(spans[0]))
    except MathParseError as exc:
        raise _Abstain(str(exc)) from exc
    if len(f.free_symbols) != 1:
        raise _Abstain("optimisation in more than one variable")
    var = next(iter(f.free_symbols))
    domain: sp.Set = sp.S.Reals
    consumed = [m.group(0), spans[0]]
    if d := _REAL_DOMAIN.search(q):
        consumed.append(d.group(0))
    elif d := _DOMAIN_RELATION.search(q):
        domain = _interval(d.group("rel"), var)
        consumed.append(d.group(0))
    rest_spans = [s for s in extract_math_spans(q) if s not in spans and not re.fullmatch(r"\s*[A-Za-z]\s*", s)]
    if any(s not in " ".join(consumed) for s in rest_spans):
        raise _Abstain("question has conditions besides the domain")
    from sympy.calculus.util import maximum, minimum

    is_max = m.group("k").lower() in ("maximum", "largest", "greatest")
    try:
        value = maximum(f, var, domain) if is_max else minimum(f, var, domain)
    except Exception as exc:
        raise _Abstain("could not optimise") from exc
    if not value.is_finite:
        raise _Abstain("the extreme value is not attained")
    try:
        attained = sp.solveset(sp.Eq(f, value), var, domain)
    except Exception as exc:
        raise _Abstain("could not confirm the extreme value is attained") from exc
    if attained is sp.S.EmptySet or isinstance(attained, sp.ConditionSet):
        raise _Abstain("the extreme value is not attained")
    goal = f"{'maximum' if is_max else 'minimum'} value of {pretty(f)}"
    allowed = {"over", "all", "real", "numbers", "number", "for", "where", "when", "is", "a", "possible", "on", "with"}
    return _checked(q, consumed, allowed, value, goal, variables=(), target=f)


def _interval(rel: str, var: sp.Symbol) -> sp.Set:
    parts = re.split(r"(<=|>=|<|>)", rel.replace(" ", ""))
    sides, ops = parts[0::2], parts[1::2]
    if len(ops) not in (1, 2):
        raise _Abstain("domain not understood")
    try:
        exprs = [parse_math(s) if s != var.name else var for s in sides]
    except MathParseError as exc:
        raise _Abstain("domain not understood") from exc
    cond = sp.true
    for (a, op, b) in zip(exprs, ops, exprs[1:], strict=False):
        cond = sp.And(cond, {"<": sp.Lt, "<=": sp.Le, ">": sp.Gt, ">=": sp.Ge}[op](a, b))
    if cond.free_symbols != {var}:
        raise _Abstain("domain not understood")
    try:
        return sp.solveset(cond, var, sp.S.Reals) if not isinstance(cond, sp.And) else sp.Intersection(
            *(sp.solveset(c, var, sp.S.Reals) for c in cond.args)
        )
    except Exception as exc:
        raise _Abstain("domain not understood") from exc


# ---------------------------------------------------------------------------
# Integer conditions
# ---------------------------------------------------------------------------
# "The smallest integer x such that 3x - 5 > 10": the inequality (or system) is solved over the reals and
# the integers in its solution set are read off, as runs of consecutive integers.

_SIGN = r"(?:(?P<sign>positive|negative|non-?negative|non-?positive)\s+)?"
_SUCH = (r"(?:such\s+that|so\s+that|for\s+which|that\s+(?:satisfy|satisfies|makes?|solves?)|which\s+satisfy|"
         r"which\s+satisfies|satisfying|with)")
_INT_EXTREME = re.compile(
    r"\b(?P<k>smallest|least|largest|greatest|biggest)\s+(?:possible\s+)?" + _SIGN + r"(?P<noun>integer|whole\s+number)"
    r"(?:\s+(?:value|solution))?(?:\s+(?:of\s+)?(?P<v>[a-z]))?\s+(?:" + _SUCH + r"|of|to)\s+(?P<cond>.+?)" + _END,
    re.I,
)
_INT_COUNT = re.compile(
    r"\bhow\s+many\s+" + _SIGN + r"(?P<noun>integers|integer\s+values|integer\s+solutions|whole\s+numbers)"
    r"(?:\s+(?:of\s+)?(?P<v>[a-z]))?\s+(?:" + _SUCH + r"|satisfy|satisfies|solve|are\s+(?:there\s+)?(?:" + _SUCH
    + r"|in\s+the\s+solution\s+set\s+of|solutions?\s+(?:of|to))|are\s+in|lie\s+in)\s+(?P<cond>.+?)" + _END,
    re.I,
)
_INT_COUNT_HAVE = re.compile(
    r"\bhow\s+many\s+" + _SIGN + r"(?P<noun>integer\s+solutions|integers)\s+does\s+(?P<cond>.+?)\s+have" + _END, re.I
)
_INT_COUNT_NUMBER = re.compile(
    r"\bnumber\s+of\s+" + _SIGN + r"(?P<noun>integers|integer\s+solutions|integer\s+values)(?:\s+(?:of\s+)?(?P<v>[a-z]))?"
    r"\s+(?:" + _SUCH + r"|of|to)\s+(?P<cond>.+?)" + _END,
    re.I,
)
_INT_SUM = re.compile(
    r"\bsum\s+of\s+(?:all\s+)?(?:the\s+)?" + _SIGN + r"(?P<noun>integers|integer\s+values|integer\s+solutions)"
    r"(?:\s+(?:of\s+)?(?P<v>[a-z]))?\s+(?:" + _SUCH + r"|of|to)\s+(?P<cond>.+?)" + _END,
    re.I,
)
_CONDITION_WORDS = {"and", "both", "the", "inequality", "inequalities", "system", "of", "following"}
_INTEGER_WORDS = {"how", "many", "there", "are", "is", "the", "find", "what", "all", "list", "number", "possible",
                  "real", "for"}
_SIGN_SETS = {
    "positive": sp.Interval(1, sp.oo),
    "negative": sp.Interval(-sp.oo, -1),
    "nonnegative": sp.Interval(0, sp.oo),
    "nonpositive": sp.Interval(-sp.oo, 0),
}


def integer_runs(s: sp.Set) -> list[tuple[sp.Expr, sp.Expr]] | None:
    """The integers of a finite union of intervals and points, as runs ``(a, b)`` of consecutive integers
    (``a``, ``b`` integers or infinite), left to right; None if the set is of another kind."""
    if s is sp.S.EmptySet:
        return []
    runs: list[tuple[sp.Expr, sp.Expr]] = []
    for part in s.args if isinstance(s, sp.Union) else (s,):
        if isinstance(part, sp.Interval):
            lo, hi = part.start, part.end
            a = lo if lo.is_infinite else sp.ceiling(lo)
            b = hi if hi.is_infinite else sp.floor(hi)
            if not lo.is_infinite and part.left_open and a == lo:
                a += 1
            if not hi.is_infinite and part.right_open and b == hi:
                b -= 1
        elif isinstance(part, sp.FiniteSet):
            for v in part.args:
                if v.is_integer:
                    runs.append((v, v))
            continue
        else:
            return None
        if not (a.is_number and b.is_number):
            return None
        if bool(a <= b):
            runs.append((a, b))
    try:
        runs.sort(key=lambda r: float(r[0]))
    except TypeError:
        return None
    merged: list[tuple[sp.Expr, sp.Expr]] = []
    for a, b in runs:
        if merged and not merged[-1][1].is_infinite and bool(a <= merged[-1][1] + 1):
            merged[-1] = (merged[-1][0], b if b.is_infinite or bool(b > merged[-1][1]) else merged[-1][1])
        else:
            merged.append((a, b))
    return merged


def _condition(cond: str) -> tuple[sp.Symbol, tuple, tuple[int, ...]]:
    spans = [s for s in extract_math_spans(cond) if not re.fullmatch(r"\s*[A-Za-z]\s*", s)]
    if not spans or not all(_INEQUALITY_SPLIT.search(s) for s in spans) or _EQ_SIGN.search(cond):
        raise _Abstain("the condition is not an inequality")
    if not _leftover_ok(cond, spans, _CONDITION_WORDS):
        raise _Abstain("the condition has words the verifier does not model")
    read = inequality_relations(cond, spans)
    if isinstance(read, str):
        raise _Abstain(read)
    return read


def _integer_condition(q: str) -> Problem | None:
    patterns = (("extreme", _INT_EXTREME), ("count", _INT_COUNT), ("count", _INT_COUNT_HAVE),
                ("count", _INT_COUNT_NUMBER), ("sum", _INT_SUM))
    found = next(((name, m) for name, pattern in patterns if (m := pattern.search(q))), None)
    if found is None:
        return None
    name, m = found
    groups = {k: v for k, v in m.groupdict().items() if v}
    noun = groups["noun"].lower()
    var, relations, rel_groups = _condition(groups["cond"])
    named = groups.get("v")
    if named and sp.Symbol(named) != var:
        raise _Abstain("the condition is about another variable")
    if not _leftover_ok(q, [m.group(0)], _INTEGER_WORDS):
        raise _Abstain("question has conditions the verifier does not model")
    sign = re.sub(r"[^a-z]", "", (groups.get("sign") or "").lower())
    if "whole" in noun:
        sign = sign or "nonnegative"
    try:
        real: sp.Set = sp.S.Reals
        for lhs, op, rhs in relations:
            real = sp.Intersection(real, sp.solveset({"<": sp.Lt, "<=": sp.Le, ">": sp.Gt, ">=": sp.Ge}[op](lhs, rhs), var, sp.S.Reals))
        allowed = sp.Intersection(real, _SIGN_SETS[sign]) if sign else real
    except (NotImplementedError, ValueError, TypeError) as exc:
        raise _Abstain("could not solve the condition") from exc
    runs = integer_runs(allowed)
    if runs is None:
        raise _Abstain("could not solve the condition")
    stated = tidy_math(_strip(groups["cond"]))
    kind = f"{sign + ' ' if sign else ''}integers"
    if name == "extreme":
        k = m.group("k").lower()
        smallest = k in ("smallest", "least")
        if not runs:
            raise _Abstain("no integer satisfies the condition")
        value = runs[0][0] if smallest else runs[-1][1]
        if value.is_infinite:
            raise _Abstain(f"there is no {k} integer")
        goal = f"{k} {kind[:-1]} {var} with {stated}"
    else:
        if runs and (runs[0][0].is_infinite or runs[-1][1].is_infinite):
            raise _Abstain("infinitely many integers satisfy the condition")
        if name == "count":
            value = sp.Integer(sum(b - a + 1 for a, b in runs))
            goal = f"number of {kind} {var} with {stated}"
        else:
            value = sp.Integer(sum((a + b) * (b - a + 1) / 2 for a, b in runs))
            goal = f"sum of the {kind} {var} with {stated}"
    problem = _value_problem(q, value, goal, variables=(var,))
    return Problem("value", raw=q, expr=problem.expr, goal=goal, variable=var, variables=(var,), relations=relations, groups=rel_groups)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def parse_value(q: str) -> Problem | None:
    """A ``value`` problem for the normalized question ``q``; ``None`` if no pattern applies, and an
    ``unknown`` problem (with the reason) if a pattern applies but the question cannot be decided."""
    from backend.app.symbolic.school import PARSERS  # school.py builds on this module

    for parser in (*PARSERS, _number_theory, _counting, _integer_condition, _function_value, _equation_goal, _extreme_value):
        try:
            problem = parser(q)
        except _Abstain as exc:
            return Problem("unknown", raw=q, note=f"value: {exc}")
        except (MathParseError, ValueError, TypeError, ZeroDivisionError, NotImplementedError, RecursionError) as exc:
            return Problem("unknown", raw=q, note=f"value: {type(exc).__name__}")
        if problem is not None:
            return problem
    return None


__all__ = ["int_value", "parse_value"]
