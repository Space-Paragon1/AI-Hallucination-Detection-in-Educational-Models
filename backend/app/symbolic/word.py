"""Word problems: run an LLM's formalization of the question, safely, and check that it is grounded.

A language model may translate a word problem into a small program (roadmap phase 13); it never judges
an answer. The program is a few lines of a tiny language::

    friday = 18                     # a quantity stated in the problem
    taken = friday * 1/3            # quantities computed from earlier ones
    unknown pounds                  # a quantity known only through a condition...
    equation: 1.5 * pounds + 2 * 40 * 0.05 = 10    # ...that the solver fills in
    answer = friday - taken + 18

This module parses that language without ``eval`` (a whitelist of Python's expression grammar, read as
exact SymPy numbers), solves its equations, and returns the value of ``answer``. It also lists the
numbers the program uses that the question does not state ("grounding"): a translation that invents a
number is not a translation, and the service refuses it (``services/formalizer.py``).

Everything here is pure and deterministic, so it runs in the verification workers under their time limit,
and the verifier version hash covers it.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass

import sympy as sp

from backend.app.symbolic.equivalence import to_complex

MAX_LINES = 40
MAX_NODES = 400
MAX_LITERAL = 10**12
MAX_EXPONENT = 64

_NAME = r"[A-Za-z_][A-Za-z0-9_]*"
_ASSIGN = re.compile(rf"^(?P<name>{_NAME})\s*=(?!=)\s*(?P<expr>.+)$")
_UNKNOWN = re.compile(rf"^unknowns?\s+(?P<names>{_NAME}(?:\s*,\s*{_NAME})*)\s*$", re.I)
_EQUATION = re.compile(r"^(?:equation|solve|eq)\s*:\s*(?P<lhs>.+?)\s*=(?!=)\s*(?P<rhs>.+)$", re.I)
_RESERVED = {"answer", "unknown", "unknowns", "equation", "solve", "eq"}


class ProgramError(ValueError):
    """The program is not valid in the formalization language, or has no single numeric answer."""


@dataclass(frozen=True)
class ProgramResult:
    value: sp.Expr                 # the exact value of ``answer``
    literals: tuple[sp.Rational, ...]  # every number the program writes, in order
    ungrounded: tuple[str, ...]    # literals the question does not state (see grounded_numbers)
    lines: tuple[str, ...]         # the program's statements, cleaned (for display)

    @property
    def grounded(self) -> bool:
        return not self.ungrounded


# ---------------------------------------------------------------------------
# Expressions
# ---------------------------------------------------------------------------

_BINOPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: sp.floor(a / b),
    ast.Mod: lambda a, b: sp.Mod(a, b),
}


def _round_half_up(x: sp.Expr, digits: sp.Expr = sp.Integer(0)) -> sp.Expr:
    if not (digits.is_Integer and abs(int(digits)) <= 12):
        raise ProgramError("round() takes a whole number of digits")
    scale = sp.Integer(10) ** int(digits)
    return sp.floor(x * scale + sp.Rational(1, 2)) / scale


_FUNCS = {
    "floor": (1, 1, sp.floor),
    "ceil": (1, 1, sp.ceiling),
    "ceiling": (1, 1, sp.ceiling),
    "abs": (1, 1, sp.Abs),
    "sqrt": (1, 1, sp.sqrt),
    "round": (1, 2, _round_half_up),
    "min": (2, 20, sp.Min),
    "max": (2, 20, sp.Max),
}


def _literal(value: object) -> sp.Rational:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ProgramError(f"unsupported constant {value!r}")
    if abs(value) > MAX_LITERAL:
        raise ProgramError("number too large")
    # repr keeps the written decimal (0.1 stays 1/10, not the nearest binary fraction).
    return sp.Rational(value) if isinstance(value, int) else sp.Rational(repr(value))


class _Reader:
    def __init__(self, env: dict[str, sp.Expr], literals: list[sp.Rational]):
        self.env = env
        self.literals = literals
        self.nodes = 0

    def read(self, text: str) -> sp.Expr:
        text = text.strip().replace("^", "**").replace("×", "*").replace("÷", "/").replace("−", "-")
        try:
            tree = ast.parse(text, mode="eval")
        except SyntaxError as exc:
            raise ProgramError(f"cannot read {text!r}") from exc
        return self._node(tree.body)

    def _node(self, node: ast.AST) -> sp.Expr:
        self.nodes += 1
        if self.nodes > MAX_NODES:
            raise ProgramError("program too long")
        if isinstance(node, ast.Constant):
            lit = _literal(node.value)
            self.literals.append(lit)
            return lit
        if isinstance(node, ast.Name):
            if node.id not in self.env:
                raise ProgramError(f"{node.id} is used before it is defined")
            return self.env[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub | ast.UAdd):
            v = self._node(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.BinOp):
            left, right = self._node(node.left), self._node(node.right)
            if isinstance(node.op, ast.Pow):
                if not (right.is_Integer and abs(int(right)) <= MAX_EXPONENT) and right != sp.Rational(1, 2):
                    raise ProgramError("exponents must be small whole numbers")
                return left**right
            op = _BINOPS.get(type(node.op))
            if op is None:
                raise ProgramError(f"operator {type(node.op).__name__} is not allowed")
            if isinstance(node.op, ast.Div | ast.FloorDiv | ast.Mod) and right == 0:
                raise ProgramError("division by zero")
            return op(left, right)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            spec = _FUNCS.get(node.func.id)
            if spec is None:
                raise ProgramError(f"function {node.func.id} is not allowed")
            lo, hi, fn = spec
            if not lo <= len(node.args) <= hi:
                raise ProgramError(f"{node.func.id}() takes {lo}-{hi} arguments")
            return fn(*[self._node(a) for a in node.args])
        raise ProgramError(f"{type(node).__name__} is not allowed")


# ---------------------------------------------------------------------------
# Programs
# ---------------------------------------------------------------------------

_FENCE = re.compile(r"```[a-zA-Z]*\s*\n(?P<body>.*?)```", re.S)


# Python words that are also ordinary names for a quantity; the ones with a meaning in expressions stay as they are.
_KEYWORD = re.compile(r"\b(raise|class|return|pass|break|import|from|global|with|del|try|yield)\b")


def program_lines(text: str) -> list[str]:
    """The statements of a program: the first fenced block if there is one, without comments."""
    m = _FENCE.search(text)
    body = m.group("body") if m else text
    out = []
    for raw in body.splitlines():
        line = raw.split("#", 1)[0].strip().rstrip(";").strip()
        line = re.sub(r"(?<=\d),(?=\d{3}\b)", "", line)  # 1,200 -> 1200
        line = _KEYWORD.sub(r"\1_", line)  # a quantity may be called "raise" or "class"
        if line:
            out.append(line)
    return out


def _real_number(expr: sp.Expr) -> sp.Expr:
    if expr.free_symbols:
        raise ProgramError("the answer still depends on an unknown")
    c = to_complex(expr)
    if c is None or abs(c.imag) > 1e-9:
        raise ProgramError("the answer is not a real number")
    return sp.nsimplify(expr) if expr.is_Float else expr


def _solve(equations: list[sp.Expr], unknowns: list[sp.Symbol]) -> dict[sp.Symbol, sp.Expr]:
    if len(equations) < len(unknowns):
        raise ProgramError("fewer equations than unknowns")
    try:
        sols = sp.solve(equations, unknowns, dict=True)
    except (NotImplementedError, ValueError, TypeError) as exc:
        raise ProgramError("the equations could not be solved") from exc
    if any(set(s) != set(unknowns) for s in sols):
        raise ProgramError("the equations do not fix a single value")  # an underdetermined family
    real = []
    for s in sols:
        vals = [to_complex(v) for v in s.values()]
        if all(v is not None and abs(v.imag) < 1e-9 for v in vals):
            real.append(s)
    if len(real) > 1:
        # Quantities in a word problem are not negative; a quadratic's negative root is not the answer.
        real = [s for s in real if all(to_complex(v).real >= -1e-9 for v in s.values())]
    if len(real) != 1:
        raise ProgramError("the equations have no single solution" if real else "the equations have no solution")
    return real[0]


def run_program(text: str, question: str = "") -> ProgramResult:
    """Run a formalization program; ``question`` is used to check that its numbers are grounded."""
    lines = program_lines(text)
    if not lines:
        raise ProgramError("empty program")
    if len(lines) > MAX_LINES:
        raise ProgramError("program too long")
    env: dict[str, sp.Expr] = {}
    literals: list[sp.Rational] = []
    reader = _Reader(env, literals)
    unknowns: list[sp.Symbol] = []
    equations: list[sp.Expr] = []
    answer: sp.Expr | None = None
    for line in lines:
        if m := _UNKNOWN.match(line):
            for name in (n.strip() for n in m.group("names").split(",")):
                if name in env or name.lower() in _RESERVED:
                    raise ProgramError(f"{name} is defined twice")
                env[name] = sp.Symbol(name)
                unknowns.append(env[name])
        elif m := _EQUATION.match(line):
            equations.append(reader.read(m.group("lhs")) - reader.read(m.group("rhs")))
        elif m := _ASSIGN.match(line):
            name = m.group("name")
            value = reader.read(m.group("expr"))
            if name == "answer":
                if answer is not None:
                    raise ProgramError("answer is defined twice")
                answer = value
            elif name in env or name.lower() in _RESERVED:
                raise ProgramError(f"{name} is defined twice")
            else:
                env[name] = value
        else:
            raise ProgramError(f"cannot read the line {line!r}")
    if answer is None:
        raise ProgramError("the program does not define answer")
    if unknowns:
        if not equations:
            raise ProgramError("unknowns without equations")
        answer = answer.subs(_solve(equations, unknowns))
    elif equations:
        raise ProgramError("equations without unknowns")
    value = _real_number(sp.simplify(answer) if answer.free_symbols else answer)
    allowed = grounded_numbers(question) if question else None
    ungrounded = tuple(dict.fromkeys(sp.sstr(lit) for lit in literals if allowed is not None and lit not in allowed))
    return ProgramResult(value, tuple(literals), ungrounded, tuple(lines))


# ---------------------------------------------------------------------------
# Grounding: which numbers may a translation of this question use?
# ---------------------------------------------------------------------------
# The numbers the question states, in digits or in words, and the conversion factors of the units it
# names. 0, 1 and 2 are always allowed: "the math and science books weigh 2 pounds each" counts two books,
# and "1 -" turns a share into the rest. Anything else (a guessed price, a made-up count) is ungrounded.

_NUMBER = re.compile(r"(?<![\w.])\$?(\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)")
_SPACED_THOUSANDS = re.compile(r"(?<![\w.,])\$?(\d{1,3}(?: \d{3})+)(?![\w,]|\.\d)")  # $400 000
_FRACTION_CHARS = {"½": (1, 2), "⅓": (1, 3), "⅔": (2, 3), "¼": (1, 4), "¾": (3, 4), "⅕": (1, 5), "⅖": (2, 5), "⅗": (3, 5),
                   "⅘": (4, 5), "⅙": (1, 6), "⅚": (5, 6), "⅛": (1, 8), "⅜": (3, 8), "⅝": (5, 8), "⅞": (7, 8)}
_COINS = {"penny": 1, "pennies": 1, "cent": 1, "nickel": 5, "dime": 10, "quarter": 25}  # in dollars: 0.05
_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
         "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_SCALES = {"hundred": 100, "thousand": 1000, "million": 10**6, "billion": 10**9}
_ORDINALS = {"half": 2, "halves": 2, "third": 3, "quarter": 4, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
             "eighth": 8, "ninth": 9, "tenth": 10, "twelfth": 12, "hundredth": 100}
_MULTIPLES = {"twice": 2, "double": 2, "doubled": 2, "pair": 2, "pairs": 2, "triple": 3, "tripled": 3, "thrice": 3,
              "quadruple": 4, "twins": 2, "triplet": 3, "triplets": 3,
              "quadruplets": 4, "quintuplets": 5, "sextuplets": 6, "septuplets": 7, "octuplets": 8, "dozen": 12, "dozens": 12, "score": 20}
# A unit word (as a word prefix) -> the conversion factors it brings.
_UNITS = {
    "second": (60,), "minute": (60,), "hour": (60, 24), "day": (24, 7, 365, 30), "daily": (7, 365, 30),
    "week": (7, 52), "weekday": (5,), "weekend": (2,), "month": (12, 30, 4), "year": (12, 52, 365), "annual": (12,), "decade": (10,),
    "century": (100,), "percent": (100,), "%": (100,), "cent": (100,), "dollar": (100,), "dime": (10,),
    "nickel": (5,), "quarter": (4, 25), "penny": (100,), "pennies": (100,), "inch": (12,), "foot": (12, 3),
    "feet": (12, 3), "yard": (3, 36), "mile": (5280, 60), "meter": (100, 1000), "metre": (100, 1000),
    "centimet": (100, 10), "millimet": (10, 1000), "kilo": (1000,), "gram": (1000,), "liter": (1000,),
    "litre": (1000,), "pound": (16,), "ounce": (16,), "gallon": (4, 128), "quart": (4, 2), "pint": (2,),
    "cup": (16,), "ton": (2000, 1000),
}


def _word_numbers(words: list[str]) -> set[int]:
    out: set[int] = set()
    for i, w in enumerate(words):
        if w in _ONES:
            out.add(_ONES.index(w))
        elif w in _TENS:
            out.add(_TENS[w])
        elif w in _SCALES:
            out.add(_SCALES[w])
            prev = words[i - 1] if i else ""
            base = _ONES.index(prev) if prev in _ONES else _TENS.get(prev)
            if base:
                out.add(base * _SCALES[w])
        elif "-" in w:
            a, _, b = w.partition("-")
            if a in _TENS and b in _ONES:
                out |= {_TENS[a], _ONES.index(b), _TENS[a] + _ONES.index(b)}
            out |= _word_numbers([a, b])
    return out


def grounded_numbers(question: str) -> set[sp.Rational]:
    """Every number a faithful translation of ``question`` may write."""
    q = question.lower()
    nums: set[sp.Rational] = {sp.Integer(0), sp.Integer(1), sp.Integer(2)}
    for m in _NUMBER.finditer(q):
        v = sp.Rational(m.group(1).replace(",", ""))
        nums.add(v)
        if q[m.end():m.end() + 1] == "%" or q[m.end():m.end() + 9].lstrip().startswith("percent"):
            # 20% may be written 0.2; 20% more or less than the whole is 120% or 80% of it.
            nums |= {v / 100, 100 - v, 100 + v, 1 - v / 100, 1 + v / 100}
    nums |= {sp.Integer(m.group(1).replace(" ", "")) for m in _SPACED_THOUSANDS.finditer(q)}
    for ch, (a, b) in _FRACTION_CHARS.items():
        if ch in q:
            nums |= {sp.Integer(a), sp.Integer(b), sp.Rational(a, b)}
    words = re.findall(r"[a-z]+(?:-[a-z]+)?|%", q)
    ints = _word_numbers(words)
    words += [part for w in words if "-" in w for part in w.split("-")]  # one-fourth, four-fifths
    nums |= {sp.Rational(value, 100) for w in words for coin, value in _COINS.items() if w.startswith(coin)}
    for w in words:
        stem = w.rstrip("s") if w not in _ORDINALS else w
        if w in _ORDINALS or stem in _ORDINALS:
            ints.add(_ORDINALS.get(w, _ORDINALS.get(stem, 0)))
        if w in _MULTIPLES:
            ints.add(_MULTIPLES[w])
        for unit, factors in _UNITS.items():
            if w.startswith(unit) or (unit == "%" and w == "%"):
                ints.update(factors)
    for n in ints:
        nums.add(sp.Integer(n))
        if n:
            nums.add(sp.Rational(1, n))  # "a quarter" may be written 0.25
    nums |= {n / 100 for n in list(nums) if n.is_Integer and 0 < n < 100 and ("%" in q or "percent" in q)}
    return nums


__all__ = ["ProgramError", "ProgramResult", "grounded_numbers", "program_lines", "run_program"]
