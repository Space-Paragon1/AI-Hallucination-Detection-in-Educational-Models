"""Matrices: read matrix literals, evaluate matrix expressions, and understand matrix questions.

Matrix notation does not survive the text normalizer (``&``, ``\\\\`` and nested brackets mean nothing
to it), so literals are found in the *raw* text first and replaced by placeholders (``§0§``, ``§1§``,
...). The rest of the text is then normalized as usual. Supported literals:

- LaTeX environments: ``pmatrix``, ``bmatrix``, ``Bmatrix``, ``matrix``, ``smallmatrix``, ``array``
  (optionally in ``\\left( ... \\right)``), and ``vmatrix`` or ``\\left| array \\right|``, which mean
  the determinant of the matrix;
- nested brackets: ``[[1, 2], [3, 4]]`` (also ``Matrix([[...]])``);
- semicolon rows: ``[1 2; 3 4]``, ``[1, 2; 3, 4]``;
- one bracketed row per line, the first optionally after a label: ``AB = [19 22]`` / ``[43 50]``.

Expressions over named matrices, literals and scalars are read by a small recursive-descent parser
(never ``eval``): ``AB``, ``2A - 3B``, ``A^2``, ``A^T``, ``A^(-1)``, ``(1/(-2)) §0§``, ``det(A)``,
``|A|``, ``tr(A)``, ``rank(A)``, ``adj(A)``, and ``I`` (the identity, when the question does not name a
matrix ``I``).

Questions: the determinant, inverse, transpose, trace, rank or eigenvalues of a matrix, or the value of
a matrix expression ("Compute AB", "Find 2A - B", "the product of A and B"). A product whose sizes do
not match, or the inverse of a singular matrix, has the ground truth "undefined". As everywhere else,
a question is claimed only when every prose word belongs to the vocabulary of these goals.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import sympy as sp

from backend.app.symbolic.normalize import normalize_text
from backend.app.symbolic.parser import MathParseError, parse_math

PLACEHOLDER = re.compile(r"§(\d+)§")
MAX_DIM = 6


class MatrixUndefined(Exception):
    """The expression has no value (sizes do not match, a singular matrix is inverted)."""


class MatrixReadError(Exception):
    """The text is not an expression this module can read."""


@dataclass(frozen=True)
class Literal:
    start: int
    end: int
    matrix: sp.ImmutableMatrix
    det: bool = False  # written with bars (vmatrix): the determinant of the matrix


# ---------------------------------------------------------------------------
# Finding literals
# ---------------------------------------------------------------------------

_ENV = re.compile(
    r"(?P<open>\\left\s*(?P<lb>[(\[|]|\\\|)\s*)?\\begin\s*\{(?P<env>[pbBvV]?matrix|smallmatrix|array)\}(?:\s*\{[^{}]*\})?"
    r"(?P<body>.*?)\\end\s*\{(?P=env)\}(?P<close>\s*\\right\s*(?:[)\]|]|\\\|))?",
    re.S,
)
_SEMI = re.compile(r"\[(?P<body>[^\[\]\n]*;[^\[\]\n]*)\]")
_ROW_LINE = re.compile(r"^(?P<prefix>[^\[\n]*?)\[(?P<row>[^\[\]\n]+)\]\s*[.,]?\s*$")
_CONT_LINE = re.compile(r"^\s*\[(?P<row>[^\[\]\n]+)\]\s*[.,]?\s*$")


def _entries(row: str) -> list[str]:
    row = row.strip()
    if "&" in row:
        return [e.strip() for e in row.split("&")]
    if "," in row:
        return [e.strip() for e in row.split(",")]
    return row.split()


def _matrix_from_rows(rows: list[list[str]], letters: frozenset[str]) -> sp.ImmutableMatrix | None:
    rows = [r for r in rows if any(e for e in r)]
    if not rows or len(rows) > MAX_DIM or any(len(r) != len(rows[0]) for r in rows) or len(rows[0]) > MAX_DIM:
        return None
    values = []
    for row in rows:
        out = []
        for entry in row:
            if not entry:
                return None
            try:
                out.append(parse_math(entry, letters))
            except MathParseError:
                return None
        values.append(out)
    return sp.ImmutableMatrix(values)


def _matching(text: str, start: int, open_ch: str = "[", close_ch: str = "]") -> int:
    depth = 0
    for i in range(start, len(text)):
        if text[i] == open_ch:
            depth += 1
        elif text[i] == close_ch:
            depth -= 1
            if depth == 0:
                return i
    return -1


def _nested_literals(text: str, letters: frozenset[str]) -> list[Literal]:
    out = []
    for m in re.finditer(r"(?:Matrix\s*\(\s*)?\[\s*\[", text):
        if out and m.start() < out[-1].end:
            continue
        open_idx = text.index("[", m.start())
        close = _matching(text, open_idx)
        if close < 0:
            continue
        inner = text[open_idx + 1 : close]
        rows = re.findall(r"\[([^\[\]]*)\]", inner)
        # Only rows and the separators between them.
        if re.sub(r"\[[^\[\]]*\]", "", inner).strip(" ,;\n\t") or not rows:
            continue
        matrix = _matrix_from_rows([_entries(r) for r in rows], letters)
        if matrix is None:
            continue
        end = close + 1
        if m.group(0).startswith("Matrix"):
            after = re.match(r"\s*\)", text[end:])
            end += after.end() if after else 0
        out.append(Literal(m.start(), end, matrix))
    return out


def find_literals(text: str, letters: frozenset[str] = frozenset()) -> list[Literal]:
    """Matrix literals in raw (un-normalized) text, in order, non-overlapping."""
    found: list[Literal] = []
    for m in _ENV.finditer(text):
        body = m.group("body")
        rows = [_entries(r) for r in re.split(r"\\\\(?:\[[^\]]*\])?", body) if r.strip() and r.strip() != "\\hline"]
        rows = [[re.sub(r"\\hline", "", e).strip() for e in r] for r in rows]
        matrix = _matrix_from_rows(rows, letters)
        if matrix is None:
            continue
        bars = m.group("env") in ("vmatrix", "Vmatrix") or (m.group("lb") or "") in ("|", "\\|")
        found.append(Literal(m.start(), m.end(), matrix, det=bars))
    taken = [(lit.start, lit.end) for lit in found]

    def free(a: int, b: int) -> bool:
        return all(b <= s or a >= e for s, e in taken)

    for lit in _nested_literals(text, letters):
        if free(lit.start, lit.end):
            found.append(lit)
            taken.append((lit.start, lit.end))
    for m in _SEMI.finditer(text):
        if not free(m.start(), m.end()):
            continue
        rows = [_entries(r) for r in m.group("body").split(";")]
        if len(rows) < 2:
            continue
        matrix = _matrix_from_rows(rows, letters)
        if matrix is not None:
            found.append(Literal(m.start(), m.end(), matrix))
            taken.append((m.start(), m.end()))
    # One bracketed row per line.
    lines = text.split("\n")
    offsets, pos = [], 0
    for line in lines:
        offsets.append(pos)
        pos += len(line) + 1
    i = 0
    while i < len(lines):
        m = _ROW_LINE.match(lines[i])
        if m and free(offsets[i], offsets[i] + len(lines[i])):
            rows = [_entries(m.group("row"))]
            j = i + 1
            while j < len(lines) and (c := _CONT_LINE.match(lines[j])):
                rows.append(_entries(c.group("row")))
                j += 1
            if j - i >= 2:
                matrix = _matrix_from_rows(rows, letters)
                if matrix is not None:
                    start = offsets[i] + m.start("row") - 1
                    end = offsets[j - 1] + len(lines[j - 1])
                    found.append(Literal(start, end, matrix))
                    taken.append((start, end))
                    i = j
                    continue
        i += 1
    return sorted(found, key=lambda lit: lit.start)


@dataclass
class Masked:
    """Text with its matrix literals replaced by placeholders, normalized."""

    text: str
    literals: list[Literal]
    raw: str = ""

    @property
    def env(self) -> dict[str, sp.ImmutableMatrix]:
        return {f"§{i}§": lit.matrix for i, lit in enumerate(self.literals)}


def mask(text: str, letters: frozenset[str] = frozenset()) -> Masked:
    literals = find_literals(text, letters)
    out, last = [], 0
    for i, lit in enumerate(literals):
        out.append(text[last : lit.start])
        out.append(f" det(§{i}§) " if lit.det else f" §{i}§ ")
        last = lit.end
    out.append(text[last:])
    raw = "".join(out)
    return Masked(normalize_text(raw), literals, raw)


# ---------------------------------------------------------------------------
# Evaluating expressions
# ---------------------------------------------------------------------------

_TOKEN = re.compile(
    r"\s*(?:(?P<ph>§\d+§)|(?P<num>\d+(?:\.\d+)?|\.\d+)|(?P<func>det|tr|trace|rank|adj|sqrt)(?![A-Za-z])"
    r"|(?P<top>top|T)(?=\s*\))|(?P<name>[A-Za-z])|(?P<op>[-+*/^(),|']))"
)
Value = sp.ImmutableMatrix | sp.Expr


def is_matrix(v) -> bool:
    return isinstance(v, sp.MatrixBase)


def _tokens(text: str) -> list[tuple[str, str]]:
    text = text.replace("{", "(").replace("}", ")").replace("[", "(").replace("]", ")")
    toks, pos = [], 0
    text = text.strip()
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m or m.end() == pos:
            raise MatrixReadError(f"unexpected {text[pos:pos + 10]!r}")
        kind = m.lastgroup
        toks.append((kind, m.group(kind)))
        pos = m.end()
        while pos < len(text) and text[pos].isspace():
            pos += 1
    return toks


class _Parser:
    def __init__(self, text: str, env: dict[str, Value], scalars: frozenset[str]):
        self.toks = _tokens(text)
        self.i = 0
        self.env = env
        self.scalars = scalars
        self.bars = 0

    def peek(self) -> tuple[str, str] | None:
        return self.toks[self.i] if self.i < len(self.toks) else None

    def take(self, value: str | None = None) -> tuple[str, str]:
        tok = self.peek()
        if tok is None or (value is not None and tok[1] != value):
            raise MatrixReadError(f"expected {value}")
        self.i += 1
        return tok

    def parse(self) -> Value:
        v = self.expr()
        if self.peek() is not None:
            raise MatrixReadError("trailing text")
        return v

    def expr(self) -> Value:
        neg = False
        if self.peek() and self.peek()[1] in "+-" and self.peek()[0] == "op":
            neg = self.take()[1] == "-"
        v = self.term()
        if neg:
            v = -v
        while (t := self.peek()) and t[0] == "op" and t[1] in "+-":
            self.take()
            w = self.term()
            v = _add(v, w if t[1] == "+" else -w)
        return v

    def _starts_factor(self) -> bool:
        t = self.peek()
        if t is None:
            return False
        if t[0] == "op":
            return t[1] == "(" or (t[1] == "|" and self.bars == 0)
        return t[0] in ("ph", "num", "func", "name")

    def term(self) -> Value:
        v = self.power()
        while True:
            t = self.peek()
            if t and t[0] == "op" and t[1] in "*/":
                self.take()
                w = self.power()
                v = _mul(v, w) if t[1] == "*" else _div(v, w)
            elif self._starts_factor():
                v = _mul(v, self.power())
            else:
                return v

    def power(self) -> Value:
        v = self.atom()
        while (t := self.peek()) and t[0] == "op" and t[1] in "^'":
            self.take()
            if t[1] == "'":
                v = _transpose(v)
                continue
            v = _pow(v, self.exponent())
        return v

    def exponent(self):
        t = self.peek()
        if t and t[0] == "op" and t[1] == "(":
            self.take()
            t2 = self.peek()
            if t2 and t2[0] == "top":
                self.take()
                self.take(")")
                return "T"
            sign = 1
            if t2 and t2[1] == "-":
                self.take()
                sign = -1
            n = self.take()
            if n[0] != "num" or "." in n[1]:
                raise MatrixReadError("exponent")
            self.take(")")
            return sign * int(n[1])
        if t and t[0] in ("name", "top") and t[1] == "T":
            self.take()
            return "T"
        sign = 1
        if t and t[1] == "-":
            self.take()
            sign = -1
        n = self.take()
        if n[0] != "num" or "." in n[1]:
            raise MatrixReadError("exponent")
        return sign * int(n[1])

    def atom(self) -> Value:
        kind, val = self.take()
        if kind == "ph":
            if val not in self.env:
                raise MatrixReadError("unknown literal")
            return self.env[val]
        if kind == "num":
            return sp.Rational(val)
        if kind == "func":
            if self.peek() and self.peek()[1] == "(":
                self.take("(")
                arg = self.expr()
                self.take(")")
            else:
                arg = self.power()
            return _func(val, arg)
        if kind == "name":
            if val in self.env:
                return self.env[val]
            if val == "I":
                return _IDENTITY
            if val in self.scalars:
                return sp.Symbol(val)
            raise MatrixReadError(f"unknown name {val}")
        if kind == "top":
            if val in self.env:
                return self.env[val]
            raise MatrixReadError("T")
        if val == "(":
            v = self.expr()
            self.take(")")
            return v
        if val == "|" and self.bars == 0:
            self.bars += 1
            v = self.expr()
            self.take("|")
            self.bars -= 1
            return _func("det", v) if is_matrix(v) else sp.Abs(v)
        raise MatrixReadError(f"unexpected {val}")


class _Identity:
    """``I`` (times a number) before its size is known."""

    def __init__(self, scale=sp.Integer(1)):
        self.scale = scale

    def __neg__(self):
        return _Identity(-self.scale)

    def sized(self, n: int) -> sp.ImmutableMatrix:
        return sp.ImmutableMatrix(self.scale * sp.eye(n))


_IDENTITY = _Identity()


def _resolve(a, b):
    """Give ``I`` the size its neighbour in a product needs."""
    if isinstance(a, _Identity) and is_matrix(b):
        a = a.sized(b.rows)
    if isinstance(b, _Identity) and is_matrix(a):
        b = b.sized(a.cols)
    if isinstance(a, _Identity) or isinstance(b, _Identity):
        raise MatrixReadError("identity of unknown size")
    return a, b


def _add(a, b):
    if isinstance(a, _Identity) and is_matrix(b):
        a = a.sized(b.rows)
    if isinstance(b, _Identity) and is_matrix(a):
        b = b.sized(a.rows)
    if is_matrix(a) != is_matrix(b) or isinstance(a, _Identity) or isinstance(b, _Identity):
        raise MatrixReadError("a matrix plus a number")
    if is_matrix(a) and a.shape != b.shape:
        raise MatrixUndefined(f"sizes {_size(a)} and {_size(b)} cannot be added")
    return a + b


def _mul(a, b):
    if isinstance(a, _Identity) and not is_matrix(b) and not isinstance(b, _Identity):
        return _Identity(a.scale * b)
    if isinstance(b, _Identity) and not is_matrix(a) and not isinstance(a, _Identity):
        return _Identity(b.scale * a)
    if isinstance(a, _Identity) or isinstance(b, _Identity):
        a, b = _resolve(a, b)
    if is_matrix(a) and is_matrix(b) and a.cols != b.rows:
        raise MatrixUndefined(f"a {_size(a)} matrix times a {_size(b)} matrix is not defined")
    out = a * b
    return sp.ImmutableMatrix(out) if is_matrix(out) else out


def _div(a, b):
    if is_matrix(b) or isinstance(b, _Identity):
        raise MatrixReadError("division by a matrix")
    if b == 0:
        raise MatrixReadError("division by zero")
    return sp.ImmutableMatrix(a / b) if is_matrix(a) else a / b


def _transpose(a):
    if not is_matrix(a):
        raise MatrixReadError("transpose of a number")
    return sp.ImmutableMatrix(a.T)


def _pow(a, e):
    if e == "T":
        return _transpose(a)
    if not is_matrix(a):
        return a**e
    if not a.is_square:
        raise MatrixUndefined(f"a {_size(a)} matrix has no powers")
    if e < 0:
        if sp.simplify(a.det()) == 0:
            raise MatrixUndefined("the matrix is singular (determinant 0), so it has no inverse")
        a, e = a.inv(), -e
    if abs(e) > 12:
        raise MatrixReadError("power too large")
    return sp.ImmutableMatrix(a**e)


def _func(name: str, a):
    if not is_matrix(a):
        if name == "sqrt":
            return sp.sqrt(a)
        raise MatrixReadError(f"{name} of a number")
    if name == "sqrt":
        raise MatrixReadError("sqrt of a matrix")
    if name == "det":
        if not a.is_square:
            raise MatrixUndefined(f"a {_size(a)} matrix has no determinant")
        return sp.expand(a.det())
    if name in ("tr", "trace"):
        if not a.is_square:
            raise MatrixUndefined(f"a {_size(a)} matrix has no trace")
        return a.trace()
    if name == "rank":
        return sp.Integer(a.rank())
    if name == "adj":
        return sp.ImmutableMatrix(a.adjugate())
    raise MatrixReadError(name)


def _size(a) -> str:
    return f"{a.rows}×{a.cols}"


def evaluate(text: str, env: dict[str, Value], scalars: frozenset[str] = frozenset()) -> Value:
    """Value of a matrix expression; raises ``MatrixReadError`` or ``MatrixUndefined``."""
    v = _Parser(text, env, scalars).parse()
    if isinstance(v, _Identity):
        raise MatrixReadError("identity of unknown size")
    return v


def matrix_text(m: sp.MatrixBase) -> str:
    """``[[1, 2], [3, 4]]`` with entries written as elsewhere in the feedback."""
    from backend.app.symbolic.equivalence import pretty

    return "[" + ", ".join("[" + ", ".join(pretty(sp.nsimplify(e) if e.is_Float else e) for e in m.row(i)) + "]" for i in range(m.rows)) + "]"


def value_text(v: Value) -> str:
    from backend.app.symbolic.equivalence import pretty

    return matrix_text(v) if is_matrix(v) else pretty(v)


def size_text(m: sp.MatrixBase) -> str:
    return _size(m)


# ---------------------------------------------------------------------------
# Questions
# ---------------------------------------------------------------------------

GOALS = ("determinant", "inverse", "transpose", "trace", "rank", "eigenvalues", "expression")
_ASSIGN = re.compile(r"\b(?P<name>[A-Z])\s*=\s*(?P<ph>§\d+§)")
_GOAL_WORD = re.compile(
    r"\b(?:its\s+(?P<its>determinant|inverse|transpose|trace|rank|eigenvalues?)\b|"
    r"(?P<goal>determinant|inverse|transpose|trace|rank|eigenvalues?)\s+of\s+(?:the\s+)?(?:(?:given|following)\s+)?"
    r"(?:matrix\s+|matrices\s+)?(?P<arg>[A-Z](?![A-Za-z])|§\d+§|\([^()]*\))?)",
    re.I,
)
_PRODUCT = re.compile(
    r"\b(?:(?:the\s+)?(?:matrix\s+)?product\s+(?:of\s+)?|multiply\s+(?:the\s+matrices\s+)?)"
    r"(?P<a>[A-Z](?![A-Za-z])|§\d+§)\s+(?:and|by|with|times)\s+(?P<b>[A-Z](?![A-Za-z])|§\d+§)",
    re.I,
)
_SUM = re.compile(r"\b(?:the\s+)?sum\s+(?:of\s+)?(?P<a>[A-Z](?![A-Za-z])|§\d+§)\s+and\s+(?P<b>[A-Z](?![A-Za-z])|§\d+§)", re.I)
_TIMES = re.compile(r"(?P<a>[A-Z](?![A-Za-z])|§\d+§)\s+times\s+(?P<b>[A-Z](?![A-Za-z])|§\d+§)")
MATRIX_WORDS = {
    "matrix", "matrices", "determinant", "inverse", "transpose", "trace", "rank", "eigenvalue", "eigenvalues",
    "product", "sum", "multiply", "times", "by", "with", "of", "and", "given", "following", "if", "where", "let",
    "it", "exists", "exist", "real", "all", "its", "find", "compute", "calculate", "evaluate", "determine", "what",
    "is", "are", "the", "an", "value", "please", "be", "matrix's", "result", "resulting", "possible", "defined",
    "show", "work", "entries", "then", "both", "for", "write", "give", "answer", "your", "exact", "form",
}
_OPERAND = r"\(?\s*([A-Z]|§\d+§)\s*\)?"
_SINGLE_GOALS = (
    ("determinant", r"\s*(?:det\s*\(\s*([A-Z]|§\d+§)\s*\)|\|\s*([A-Z]|§\d+§)\s*\|)\s*"),
    ("inverse", rf"\s*{_OPERAND}\s*\^\s*\(?\s*-\s*1\s*\)?\s*"),
    ("transpose", rf"\s*{_OPERAND}\s*\^\s*\(?\s*(?:T|top)\s*\)?\s*"),
    ("trace", r"\s*(?:tr|trace)\s*\(\s*([A-Z]|§\d+§)\s*\)\s*"),
)
_CANDIDATE = re.compile(
    r"(?:\b(?:det|tr|trace|rank|adj)\s*\(|[A-Z](?![a-z])|[§|(\d-])"
    r"(?:\b(?:det|tr|trace|rank|adj)\b|[A-Z](?![a-z])|[0-9§()^+\-*/|'. ])*"
)
_MATRIX_HINT = re.compile(r"\b(?:matrix|matrices|determinant|eigenvalues?|transpose)\b|\\begin\s*\{[pbBvV]?matrix\}|\[\s*\[", re.I)


@dataclass(frozen=True)
class MatrixTask:
    goal: str
    expr: str  # the expression whose value is asked for ("A*B", "§0§"), in evaluator syntax
    names: tuple[tuple[str, sp.ImmutableMatrix], ...]
    truth: object = None  # Value, or None when undefined
    undefined: str = ""  # why the value does not exist
    operands: tuple[str, ...] = ()  # names or placeholders the goal applies to
    literals: tuple[sp.ImmutableMatrix, ...] = field(default_factory=tuple)

    @property
    def env(self) -> dict[str, Value]:
        env = dict(self.names)
        env.update({f"§{i}§": m for i, m in enumerate(self.literals)})
        return env


def looks_like_matrix_question(question: str) -> bool:
    return bool(_MATRIX_HINT.search(question)) or bool(find_literals(question))


def _letters_in(literals: list[Literal]) -> frozenset[str]:
    out: set[str] = set()
    for lit in literals:
        out |= {s.name for s in lit.matrix.free_symbols}
    return frozenset(out)


def parse_matrix_question(question: str):
    """``(MatrixTask, description)`` for a matrix question, ``("unknown", note)`` if it is one this module
    cannot model, or ``None`` if it is not about matrices."""
    if not looks_like_matrix_question(question):
        return None
    masked = mask(question)
    if not masked.literals:
        return ("unknown", "matrix question without a matrix this verifier can read")
    text = masked.text
    names: dict[str, sp.ImmutableMatrix] = {}
    for m in _ASSIGN.finditer(text):
        names[m.group("name")] = masked.literals[int(m.group("ph")[1:-1])].matrix
    rest = _ASSIGN.sub(" ", text)
    goal, expr_text, operands = "", "", ()
    if (m := _GOAL_WORD.search(rest)) is not None:
        goal = (m.group("goal") or m.group("its")).lower()
        goal = "eigenvalues" if goal.startswith("eigen") else goal
        arg = m.group("arg") if m.group("goal") else None
        if not arg:
            pool = list(names) or [f"§{i}§" for i in range(len(masked.literals))]
            if len(pool) != 1:
                return ("unknown", "matrix goal without a single matrix to apply it to")
            arg = pool[0]
        arg = arg.strip()
        operands = (arg,)
        expr_text = {"determinant": f"det({arg})", "inverse": f"({arg})^(-1)", "transpose": f"({arg})^(T)",
                     "trace": f"tr({arg})", "rank": f"rank({arg})", "eigenvalues": arg}[goal]
        rest = rest[: m.start()] + " " + rest[m.end():]
    elif (m := _PRODUCT.search(rest) or _TIMES.search(rest)) is not None:
        goal, expr_text, operands = "expression", f"{m.group('a')}*{m.group('b')}", (m.group("a"), m.group("b"))
        rest = rest[: m.start()] + " " + rest[m.end():]
    elif (m := _SUM.search(rest)) is not None:
        goal, expr_text, operands = "expression", f"{m.group('a')}+{m.group('b')}", (m.group("a"), m.group("b"))
        rest = rest[: m.start()] + " " + rest[m.end():]
    else:
        # A bare expression after the instruction: "Compute AB", "Find 2A - B", "det(A)", "Evaluate |vmatrix|".
        env = dict(names)
        env.update(masked.env)
        for cand in sorted({c.group(0).strip(" .") for c in _CANDIDATE.finditer(rest)}, key=len, reverse=True):
            if not re.search(r"[A-Z§]", cand):
                continue
            try:
                evaluate(cand, env)
            except MatrixUndefined:
                pass
            except (MatrixReadError, TypeError, ValueError, AttributeError, sp.ShapeError, sp.NonSquareMatrixError):
                continue
            goal, expr_text = "expression", cand
            for name, pattern in _SINGLE_GOALS:
                single = re.fullmatch(pattern, cand)
                if single:
                    goal, operands = name, (next(g for g in single.groups() if g),)
                    break
            rest = rest.replace(cand, " ", 1)
            break
    if not goal:
        return ("unknown", "matrix question with a goal the verifier does not model")
    # Scope: every remaining prose word must belong to the vocabulary.
    leftover = re.sub(r"§\d+§", " ", rest)
    words = {w.lower() for w in re.findall(r"[A-Za-z']{2,}", leftover)}
    extra = sorted(w for w in words if w not in MATRIX_WORDS)
    if extra:
        return ("unknown", "question has conditions the verifier does not model: " + ", ".join(extra[:6]))
    if re.search(r"[=<>]", re.sub(r"§\d+§", "", leftover)):
        return ("unknown", "matrix question with a condition the verifier does not model")
    task = MatrixTask(goal, expr_text, tuple(names.items()), literals=tuple(lit.matrix for lit in masked.literals),
                      operands=tuple(operands))
    env = task.env
    scalars = _letters_in(masked.literals)
    try:
        if goal == "eigenvalues":
            m = evaluate(expr_text, env, scalars)
            if not is_matrix(m) or not m.is_square:
                return ("unknown", "eigenvalues of a non-square matrix")
            if m.free_symbols:
                return ("unknown", "eigenvalues of a matrix with letters")
            values = []
            for v, mult in m.eigenvals().items():
                if not v.is_real:
                    return ("unknown", "complex eigenvalues are not supported")
                values += [sp.nsimplify(v)] * mult
            truth = tuple(sorted(values, key=float))
        else:
            truth = evaluate(expr_text, env, scalars)
            if is_matrix(truth) and goal == "expression" and not truth.free_symbols:
                truth = sp.ImmutableMatrix(truth.applyfunc(sp.nsimplify))
    except MatrixUndefined as exc:
        return MatrixTask(goal, expr_text, task.names, None, str(exc), task.operands, task.literals)
    except (MatrixReadError, TypeError, ValueError, AttributeError, NotImplementedError) as exc:
        return ("unknown", f"matrix expression not understood: {exc}")
    return MatrixTask(goal, expr_text, task.names, truth, "", task.operands, task.literals)


def describe_task(task: MatrixTask) -> str:
    target = _display_expr(task.operands[0]) if task.operands else ""
    if task.goal in ("determinant", "inverse", "transpose", "trace", "rank", "eigenvalues") and target:
        return f"Find the {task.goal} of {target}"
    return f"Compute {_display_expr(task.expr)}"


def _display_expr(text: str) -> str:
    text = PLACEHOLDER.sub("the matrix", text)
    text = text.replace("^(-1)", "⁻¹").replace("^(T)", "ᵀ").replace("*", "")
    text = re.sub(r"\((\w)\)(?=[⁻ᵀ])", r"\1", text)
    return text
