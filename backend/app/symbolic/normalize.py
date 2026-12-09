"""Normalize free-form math text (Unicode, LaTeX, Markdown) into a plain ASCII dialect.

The output dialect is what ``parser.parse_math`` accepts: ``^`` for powers, ``*`` / ``/`` for
products and quotients, ``sqrt(...)``, ``abs(...)``, ``pi``, ``oo`` for infinity, ``->`` for
"tends to", and ``∫`` / ``lim`` markers for calculus prompts.
"""

from __future__ import annotations

import re

_SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
_SUPERSCRIPT_RUN = re.compile(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+")

_UNICODE_REPLACEMENTS = {
    "−": "-",   # minus sign
    "–": "-",   # en dash (frequently used as minus)
    "—": " - ",
    "×": "*",
    "·": "*",
    "⋅": "*",
    "∙": "*",
    "÷": "/",
    "∕": "/",
    "π": "pi",
    "∞": "oo",
    "→": "->",
    "⟶": "->",
    "⇒": "=>",
    "⟹": "=>",
    "⌊": "floor(",
    "⌋": ")",
    "⌈": "ceiling(",
    "⌉": ")",
    "≤": "<=",
    "≥": ">=",
    "!=": "≠",  # keep inequations distinct from equations (span extraction drops "!")
    "“": '"',
    "”": '"',
    "’": "'",
    "\u00a0": " ",
    "\u2009": " ",
    "\u202f": " ",
}

_LATEX_SIMPLE = [
    (r"\\left\s*\(", "("),
    (r"\\right\s*\)", ")"),
    # Square brackets are kept: they close intervals ("(-oo, 1/2]"); expressions map them to parentheses later.
    (r"\\left\s*\[", "["),
    (r"\\right\s*\]", "]"),
    (r"\\left\s*\|", "|"),
    (r"\\right\s*\|", "|"),
    (r"\\left\s*\\\{", "("),
    (r"\\right\s*\\\}", ")"),
    (r"\\left\.?", ""),
    (r"\\right\.?", ""),
    (r"\\cdot|\\times|\\ast", "*"),
    (r"\\div", "/"),
    (r"\\pm", "±"),
    (r"\\mp", "∓"),
    (r"\\infty", "oo"),
    (r"\\pi", "pi"),
    (r"\\to|\\rightarrow|\\longrightarrow", "->"),
    (r"\\Rightarrow|\\implies|\\Longrightarrow", "=>"),
    (r"\\leqslant|\\leq?\b", "<="),
    (r"\\geqslant|\\geq?\b", ">="),
    (r"\\lt\b", "<"),
    (r"\\gt\b", ">"),
    (r"\\cup\b", " ∪ "),
    (r"\\cap\b", " ∩ "),
    (r"\\neq?", "≠"),
    (r"\\approx", "≈"),
    (r"\\int", "∫"),
    (r"\\lim", "lim"),
    (r"\\(arcsin|arccos|arctan|sinh|cosh|tanh|sin|cos|tan|sec|csc|cot|ln|log|exp)\b", r"\1"),
    (r"\\(?:,|;|!|:|quad|qquad)", " "),
    (r"\\(?:displaystyle|textstyle)", ""),
    (r"\\mathrm\{d\}", "d"),
    (r"\\,", " "),
    (r"\\lfloor", "floor("),
    (r"\\rfloor", ")"),
    (r"\\lceil", "ceiling("),
    (r"\\rceil", ")"),
]


def _replace_braced_command(text: str, command: str, n_args: int, render) -> str:
    """Replace ``\\command{a}{b}`` (with nested braces) using ``render(*args)``."""
    pattern = re.compile(r"\\" + command + r"\s*\{")
    while True:
        m = pattern.search(text)
        if not m:
            return text
        args: list[str] = []
        pos = m.end() - 1  # at the opening brace
        ok = True
        for _ in range(n_args):
            while pos < len(text) and text[pos].isspace():
                pos += 1
            if pos >= len(text) or text[pos] != "{":
                ok = False
                break
            depth, start = 0, pos
            while pos < len(text):
                if text[pos] == "{":
                    depth += 1
                elif text[pos] == "}":
                    depth -= 1
                    if depth == 0:
                        break
                pos += 1
            if depth != 0:
                ok = False
                break
            args.append(text[start + 1 : pos])
            pos += 1
        if not ok:
            # Malformed: drop the command name so we don't loop forever.
            text = text[: m.start()] + text[m.start() + 1 + len(command) :]
            continue
        text = text[: m.start()] + render(*args) + text[pos:]


def extract_boxed(text: str) -> str | None:
    """Return the contents of the last ``\\boxed{...}`` (or ``\\fbox{...}``), if any."""
    last = None
    for m in re.finditer(r"\\(?:boxed|fbox)\s*\{", text):
        depth, pos = 0, m.end() - 1
        while pos < len(text):
            if text[pos] == "{":
                depth += 1
            elif text[pos] == "}":
                depth -= 1
                if depth == 0:
                    last = text[m.end() : pos]
                    break
            pos += 1
    return last


_LATEX_DERIV = re.compile(
    r"\\[dt]?frac\s*\{\s*d\s*(?:\^\s*\{?(\d)\}?)?\s*([a-z]?)\s*\}\s*\{\s*d\s*([a-z])\s*(?:\^\s*\{?\d\}?)?\s*\}"
)


_MIXED_NUMBER = re.compile(r"(?<![\d.)}^_])(\d+)\s*\\[dt]?frac\s*\{\s*(\d+)\s*\}\s*\{\s*(\d+)\s*\}")
# 12,345 and 1,234,567 (but not "(5,100)", "1,2,3" or "3, 600"); LaTeX writes 1{,}000.
_THOUSANDS = re.compile(r"(?<![\d.,(\[])(\d{1,3})((?:,\d{3})+)(?![\d,])")
_LATEX_THOUSANDS = re.compile(r"(\d)\{,\}(?=\d{3})")
# n!, (n-1)!, 8!. Inside $...$, \(...\) or \[...\] a "!" is always a factorial. In plain text it is one
# only where an operator, relation or bracket follows, so "the answer is 5!" (an exclamation) is left
# alone. Double factorials (5!!) and nested parentheses are not converted, so the parser rejects them.
_FACTORIAL_OPERAND = r"(?<![A-Za-z0-9_.!\\])(\d+|\([^()]{1,60}\)|[A-Za-z])!(?![=!])"
_FACTORIAL_IN_MATH = re.compile(_FACTORIAL_OPERAND)
_FACTORIAL = re.compile(_FACTORIAL_OPERAND + r"(?=\s*(?:[-+*/^=)}<>,≈]|\\cdot|\\times))")
_MATH_SEGMENT = re.compile(r"\$\$.+?\$\$|\$.+?\$|\\\(.+?\\\)|\\\[.+?\\\]", re.S)
_MULTI_ARG_CALL = re.compile(r"\b(gcd|lcm|binomial)\s*\(([^()]*)\)")


def _tight_arguments(m: re.Match) -> str:
    """gcd(180, 168) -> gcd(180,168): keep a call one word so prose splitting does not break it."""
    return m.group(1) + "(" + re.sub(r"\s*,\s*", ",", m.group(2)) + ")"


def _latex_to_plain(text: str) -> str:
    # \frac{d}{dx} -> d/dx, \frac{d^2}{dx^2} -> d^2/dx^2, \frac{dy}{dx} -> dy/dx (before \frac).
    text = _LATEX_DERIV.sub(
        lambda m: f"d{'^' + m.group(1) if m.group(1) else ''}{m.group(2)}/d{m.group(3)}{'^' + m.group(1) if m.group(1) else ''} ",
        text,
    )
    text = _replace_braced_command(text, "boxed", 1, lambda a: a)
    text = _replace_braced_command(text, "fbox", 1, lambda a: a)
    text = _replace_braced_command(text, "text", 1, lambda a: " " + a + " ")
    text = _replace_braced_command(text, "textbf", 1, lambda a: a)
    text = _replace_braced_command(text, "mathrm", 1, lambda a: a)
    text = _replace_braced_command(text, "mathbf", 1, lambda a: a)
    text = _replace_braced_command(text, "operatorname", 1, lambda a: a)
    for cmd in ("dbinom", "tbinom", "binom"):
        text = _replace_braced_command(text, cmd, 2, lambda a, b: f"binomial({a},{b})")
    # Mixed numbers: 4\frac{5}{8} is 4 + 5/8 (textbook convention), not 4 * 5/8.
    text = _MIXED_NUMBER.sub(r"(\1 + \2/\3)", text)
    for cmd in ("dfrac", "tfrac", "frac"):
        text = _replace_braced_command(text, cmd, 2, lambda a, b: f"(({a})/({b}))")
    # \sqrt[n]{a}
    text = re.sub(
        r"\\sqrt\s*\[([^\]]+)\]\s*\{([^{}]+)\}", lambda m: f"(({m.group(2)})^(1/({m.group(1)})))", text
    )
    text = _replace_braced_command(text, "sqrt", 1, lambda a: f"sqrt({a})")
    for pattern, repl in _LATEX_SIMPLE:
        text = re.sub(pattern, repl, text)
    # Powers / subscripts with braces: ^{...} -> ^(...), keep _{...} for lim/int bounds.
    text = re.sub(r"\^\s*\{([^{}]*)\}", r"^(\1)", text)
    text = text.replace("\\{", "(").replace("\\}", ")")
    # Any remaining unknown command: drop the backslash so prose survives.
    text = re.sub(r"\\([A-Za-z]+)", r"\1", text)
    return text


def _strip_markdown(text: str) -> str:
    # ``**`` between operands is a power (x**2, x ** 2); elsewhere it is bold markup.
    text = re.sub(r"(?<=[\w)\]])\*\*(?=[\w(\[\-])", "^", text)
    text = re.sub(r"(?<=[\w)\]])\s+\*\*\s+(?=[\w(\[\-])", "^", text)
    text = text.replace("**", "").replace("__", " ")
    text = re.sub(r"`+", "", text)
    text = re.sub(r"^\s{0,3}#{1,6}\s*", "", text, flags=re.M)  # headings
    return text


def _strip_math_delimiters(text: str) -> str:
    text = text.replace("$$", " ").replace("$", " ")
    text = re.sub(r"\\\(|\\\)|\\\[|\\\]", " ", text)
    return text


def normalize_text(text: str) -> str:
    """Normalize a whole question or answer while preserving line structure."""
    if not text:
        return ""
    for src, dst in _UNICODE_REPLACEMENTS.items():
        text = text.replace(src, dst)
    text = _SUPERSCRIPT_RUN.sub(lambda m: "^(" + m.group(0).translate(_SUPERSCRIPTS) + ")", text)
    text = re.sub(r"√\s*\(", "sqrt(", text)
    text = re.sub(r"√\s*([0-9A-Za-z.]+)", r"sqrt(\1)", text)
    text = _strip_markdown(text)
    text = _LATEX_THOUSANDS.sub(r"\1", text)
    text = _THOUSANDS.sub(lambda m: m.group(1) + m.group(2).replace(",", ""), text)
    text = _MATH_SEGMENT.sub(lambda m: _FACTORIAL_IN_MATH.sub(r"factorial(\1)", m.group(0)), text)
    text = _strip_math_delimiters(text)
    text = _FACTORIAL.sub(r"factorial(\1)", text)
    text = _latex_to_plain(text)
    text = _MULTI_ARG_CALL.sub(_tight_arguments, text)
    text = re.sub(r"\b(?:negative|minus)\s+(?:infinity|oo)\b", "-oo", text, flags=re.I)
    text = re.sub(r"\b(?:positive\s+|plus\s+)?infinity\b", "oo", text, flags=re.I)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


# Trailing prose punctuation, except a "!" right after a digit or ")": "5!" may be a factorial that
# could not be placed, and reading it as 5 would be wrong, so it is kept and the parser rejects it.
_TRAILING_PUNCT = re.compile(r"(?:[.,;:?]|(?<![0-9)])!)+$")


def strip_trailing_punctuation(text: str) -> str:
    return _TRAILING_PUNCT.sub("", text)


def normalize_expression(expr: str) -> str:
    """Normalize a single math expression (already isolated from prose)."""
    expr = normalize_text(expr)
    # .5 -> 0.5 (before trimming punctuation so the leading dot survives)
    expr = re.sub(r"(?<![\d.])\.(\d)", r"0.\1", expr)
    expr = strip_trailing_punctuation(expr.strip()).lstrip(",;:!?").strip()
    # |a| -> abs(a)  (non-nested bars only)
    expr = re.sub(r"\|([^|]+)\|", r"abs(\1)", expr)
    expr = expr.replace("[", "(").replace("]", ")").replace("{", "(").replace("}", ")")
    # Infinity spelled out
    expr = re.sub(r"\b(?:infinity|inf)\b", "oo", expr, flags=re.I)
    return expr.strip()
