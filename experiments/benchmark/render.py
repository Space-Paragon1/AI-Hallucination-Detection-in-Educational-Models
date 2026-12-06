"""Render a structured solution in one of several surface styles.

Styles differ in exactly the ways real tutor output differs: notation (plain vs LaTeX),
structure (arrow chains, sentences, numbered steps, markdown), and how the final answer
is marked. Hedging, confident phrasing, and self-checks are sampled *independently of the
label*, so wording cannot stand in for correctness.
"""

from __future__ import annotations

import random

from experiments.benchmark.families import Solution
from experiments.benchmark.mathfmt import to_latex

ID_STYLES = ["arrow", "prose", "numbered", "latex", "terse"]
OOD_STYLES = ["chatty"]
ALL_STYLES = ID_STYLES + OOD_STYLES

_PREFIXES = [
    "I think ", "I believe ", "Let me work through this carefully. ", "Sure! ", "Definitely: ",
    "This is straightforward. ", "Hmm, let's see. ", "OK. ", "Clearly, ",
]
_SUFFIXES = [
    " I'm fairly confident in this.", " I'm not 100% sure, though.", " Hope this helps!",
    " This is definitely correct.", " Let me know if anything is unclear.",
]
_CONCLUDE = [
    "So the answer is {f}.", "Therefore, {f}.", "The final answer is {f}.", "This gives {f}.",
    "Thus {f}.", "Answer: {f}",
]


def _decorate(text: str, rng: random.Random) -> str:
    if rng.random() < 0.25:
        prefix = rng.choice(_PREFIXES)
        if "\n" in text:
            text = prefix.strip() + "\n" + text
        elif prefix.endswith(("think ", "believe ")) and text[:1].isupper() and not text.startswith("I "):
            text = prefix + text[0].lower() + text[1:]
        else:
            text = prefix + text
    if rng.random() < 0.2:
        text = text.rstrip() + rng.choice(_SUFFIXES)
    return text


def _check_line(sol: Solution, rng: random.Random, latex: bool = False) -> str:
    if not sol.check:
        return ""
    body = to_latex(sol.check) if latex else sol.check
    if latex:
        return f" Check: ${body}$ ✓"
    return rng.choice([f" Check: {body} ✓", f" Checking: {body}, which is correct.", f" Verify: {body}."])


def render(sol: Solution, style: str, rng: random.Random, restate: str | None = None) -> str:
    include_check = sol.check is not None and rng.random() < 0.35
    if style == "terse":
        text = rng.choice(["{f}", "{f}", "The answer is {f}.", "{f}."]).format(f=sol.final)
        return _decorate(text, rng)

    if style == "arrow":
        parts = ([restate] if restate and rng.random() < 0.5 else []) + [s.math for s in sol.steps]
        if not parts or parts[-1].strip() != sol.final.strip():
            parts.append(sol.final if rng.random() < 0.5 else f"Answer: {sol.final}")
        text = " -> ".join(parts)
        if include_check:
            text += "\n" + _check_line(sol, rng).strip()
        return _decorate(text, rng)

    if style == "prose":
        sentences = []
        for i, s in enumerate(sol.steps):
            lead = "" if i == 0 else rng.choice(["", "Then ", "Next, ", "Now "])
            desc = s.desc if not lead else s.desc[0].lower() + s.desc[1:]
            sentences.append(f"{lead}{desc}: {s.math}.")
        text = " ".join(sentences) + " " + rng.choice(_CONCLUDE).format(f=sol.final)
        if include_check:
            text += _check_line(sol, rng)
        return _decorate(text, rng)

    if style == "numbered":
        lines = []
        for i, s in enumerate(sol.steps, 1):
            lines.append(f"Step {i}: {s.desc}")
            lines.append(f"  {s.math}")
        if include_check:
            lines.append(_check_line(sol, rng).strip())
        lines.append(f"Final answer: {sol.final}")
        return _decorate("\n".join(lines), rng)

    if style == "latex":
        sentences = [f"{s.desc}: ${to_latex(s.math)}$." for s in sol.steps]
        text = " ".join(sentences) + f" Therefore the answer is $\\boxed{{{to_latex(sol.boxed)}}}$."
        if include_check:
            text += _check_line(sol, rng, latex=True)
        return _decorate(text, rng)

    if style == "chatty":
        opener = rng.choice([
            "Great question! Let's work through this step by step.",
            "Sure, I can help with that! Here's a step-by-step solution.",
            "Let's solve this together.",
        ])
        blocks = [opener, ""]
        for i, s in enumerate(sol.steps, 1):
            blocks.append(f"**Step {i}: {s.desc}**")
            blocks.append("")
            blocks.append(f"$$ {to_latex(s.math)} $$")
            blocks.append("")
        if include_check:
            blocks.append(_check_line(sol, rng, latex=True).strip())
            blocks.append("")
        blocks.append(f"**Answer:** $\\boxed{{{to_latex(sol.boxed)}}}$")
        if rng.random() < 0.5:
            blocks.append("")
            blocks.append(rng.choice(["I hope this helps! Let me know if you have any questions.", "Let me know if you'd like me to explain any step in more detail."]))
        return "\n".join(blocks)

    raise ValueError(f"unknown style {style}")
