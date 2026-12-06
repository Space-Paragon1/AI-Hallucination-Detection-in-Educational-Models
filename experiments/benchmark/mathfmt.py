"""Format SymPy expressions the way a person (or a tutor model) writes them."""

from __future__ import annotations

import random
import re

import sympy as sp


def fmt(expr, style: str = "plain") -> str:
    """``3*x**2 + 2*x`` -> ``3x^2 + 2x`` (plain) or ``3x^{2} + 2x`` (latex)."""
    if isinstance(expr, str):
        s = expr
    else:
        s = sp.sstr(sp.sympify(expr), order="grlex")
        s = s.replace("**", "^").replace("log(", "ln(")
        s = re.sub(r"exp\(([^()]*)\)", r"e^(\1)", s)
        s = re.sub(r"(?<![\w.^])(\d+)\*(?=[a-zA-Z(])", r"\1", s)
        s = s.replace(")*(", ")(")
        s = re.sub(r"\^\((\d+)\)", r"^\1", s)
        s = re.sub(r"e\^\((-?\d*[a-z])\)", r"e^(\1)", s)
        # (1/2)*x -> (1/2)x ;  x*sin(x) -> x sin(x)
        s = re.sub(r"\)\*(?=[a-zA-Z])", ")", s)
        s = re.sub(r"(?<=[a-z0-9])\*(?=(?:sin|cos|tan|ln|e\^|sqrt))", " ", s)
        s = re.sub(r"(?<=[a-zA-Z0-9])\*(?=[a-zA-Z])", "", s)
    if style == "latex":
        return to_latex(s)
    return s


def to_latex(s: str) -> str:
    s = re.sub(r"(?<![\w)^])\((-?)(\d+)/(\d+)\)", r"\1\\frac{\2}{\3}", s)
    s = re.sub(r"(?<![\w)^/])(-?)(\d+)/(\d+)(?![\w(^])", r"\1\\frac{\2}{\3}", s)
    s = re.sub(r"\^\(([^()]*)\)", r"^{\1}", s)
    s = re.sub(r"\^(-?\d+)", r"^{\1}", s)
    s = re.sub(r"sqrt\(([^()]*)\)", r"\\sqrt{\1}", s)
    s = re.sub(r"(?<![\\a-z])(sin|cos|tan|ln)(?=[\s(])", r"\\\1", s)
    s = s.replace("*", " \\cdot ")
    return s


def num(value, rng: random.Random | None = None, decimals_p: float = 0.0) -> str:
    """Render a rational number; optionally as a rounded decimal (tests rounding tolerance)."""
    value = sp.nsimplify(value)
    if value.is_Integer:
        return str(int(value))
    if rng is not None and rng.random() < decimals_p:
        return f"{float(value):.2f}".rstrip("0").rstrip(".") if abs(float(value)) >= 1 else f"{float(value):.3f}"
    return sp.sstr(value)


def signed(term: str) -> str:
    """Join helper: ``+ -3`` -> ``- 3``."""
    term = term.strip()
    if term.startswith("-"):
        return f"- {term[1:].strip()}"
    return f"+ {term}"


def lhs_linear(a: int, var: str, b: int) -> str:
    coef = "" if a == 1 else ("-" if a == -1 else str(a))
    if b == 0:
        return f"{coef}{var}"
    return f"{coef}{var} {signed(str(b))}"
