"""Find the mathematics inside free-form tutor answers.

Two jobs:

* ``extract_chains``: every ``A = B (= C ...)`` relation in reading order, with the step
  it came from. These are the "steps" the step verifier checks.
* ``extract_final_region``: the text in which the answer states its final claim
  (``\\boxed{}``, "the answer is ...", "therefore ...", or, failing that, the last relation).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from backend.app.symbolic.normalize import extract_boxed, normalize_text
from backend.app.symbolic.parser import CONSTANTS, FUNCTIONS, GREEK

_CALC_TOKENS = {"lim", "dx", "dy", "dt", "du", "d"}
_MATH_NAMES = {n.lower() for n in [*FUNCTIONS, *CONSTANTS, *GREEK, *_CALC_TOKENS]}

# Short English words that would otherwise look like products of single-letter variables.
_STOPWORDS = {
    "a", "i", "am", "an", "as", "at", "be", "by", "do", "go", "he", "if", "in", "is", "it",
    "me", "my", "no", "of", "ok", "on", "or", "so", "to", "up", "us", "we", "and", "are",
    "but", "can", "for", "get", "got", "has", "her", "him", "his", "how", "its", "let", "not",
    "now", "our", "out", "see", "she", "the", "too", "use", "was", "way", "who", "why", "yes",
    "you", "all", "any", "may", "new", "one", "two", "six", "ten", "per", "via", "also",
    "both", "each", "from", "into", "than", "that", "then", "them", "they", "this", "thus",
    "true", "what", "when", "will", "with", "your", "here", "just", "only", "same", "sides",
    "side", "step", "steps", "plug", "back", "gives", "means", "check", "zero", "term",
    "terms", "value", "rule", "note", "hence", "since", "which", "where", "there", "first",
    "solve", "solving", "answer", "final", "result", "equals", "equal", "find", "write",
    "subtract", "add", "divide", "multiply", "factor", "set", "gets",
}
# Words that commonly appear inside math: "x is 3", "2 and 3" are handled by the final-answer logic.
_REL_RE = re.compile(r"(?<![<>!=])(=|≈)(?!=)")
_OPERATOR_CHARS = set("=+-*/^()<>≈±∫√|'")
_LIST_MARKER = re.compile(r"^\s*(?:[-*•]|step\s*\d+\s*[:.)-]?|\(\w\))\s+", re.I)
_NUMBERED_MARKER = re.compile(r"^\s*\d{1,2}[.)]\s+")


def _strip_word(word: str) -> tuple[str, bool]:
    """Strip surrounding prose punctuation; report whether the word ends a clause."""
    # A trailing period is never a decimal point ("3." ends a sentence), so strip it too.
    ends = False
    w = word.strip("\"“”")
    while w and w[-1] in ",;:!?.":
        if w[-1] == "!" and len(w) > 1 and w[-2] in "0123456789)":
            break  # "5!" may be a factorial the normalizer could not place: keep it so parsing fails
        ends = True
        w = w[:-1]
    return w.lstrip(",;:!?\"'"), ends


def _letters_ok(run: str) -> bool:
    low = run.lower()
    if low in _MATH_NAMES or len(run) == 1:
        return True
    if low in _STOPWORDS or len(run) > 8:
        return False
    # Decompose into known names + single letters (e.g. "xsinx", "dx"); allow ≤2 bare letters.
    i, singles = 0, 0
    names = sorted(_MATH_NAMES, key=len, reverse=True)
    while i < len(low):
        for name in names:
            if len(name) > 1 and low.startswith(name, i):
                i += len(name)
                break
        else:
            singles += 1
            i += 1
    return singles <= 2


# Function names that are also English words count as math only when called: floor(x), not "the floor".
_WORDLIKE_FUNCTIONS = {"floor", "ceiling", "ceil", "factorial", "binomial", "gcd", "lcm"}

_CONTRACTION = re.compile(r"^[A-Za-z]+'(?:m|s|t|re|ve|ll|d)$", re.I)


def is_mathy(word: str) -> bool:
    if not word:
        return False
    if _CONTRACTION.match(word):
        return False  # I'm, it's, let's, don't
    if word.lower() in _STOPWORDS:
        return False
    if not re.search(r"[0-9A-Za-z=+\-*/^()<>≈±∫√|]", word):
        return False
    if re.fullmatch(r"[-=]{2,}|\.+", word):
        return False
    runs = re.findall(r"[A-Za-z]+", word)
    if any(r.lower() in _WORDLIKE_FUNCTIONS and not re.search(r.lower() + r"\s*\(", word.lower()) for r in runs):
        return False  # "the floor", "ceiling" in prose; floor(x) only as a call
    return not (runs and not all(_letters_ok(r) for r in runs))


def _balance(span: str) -> str:
    span = span.strip()
    # Trim unmatched parentheses at the edges.
    while span.startswith("(") and span.count("(") > span.count(")"):
        span = span[1:].strip()
    while span.endswith(")") and span.count(")") > span.count("("):
        span = span[:-1].strip()
    return span


_AMBIGUOUS_LETTERS = {"a", "A", "i", "I"}
_OPERATOR_EDGE = re.compile(r"^[=+\-*/^<>≈]|[=+\-*/^<>≈]$")


def extract_math_spans(text: str) -> list[str]:
    """Maximal runs of math-looking words inside a line of prose."""
    spans: list[str] = []
    current: list[str] = []
    words = [_strip_word(raw) for raw in text.split()]
    for i, (word, ends) in enumerate(words):
        mathy = is_mathy(word)
        if not mathy and word in _AMBIGUOUS_LETTERS:
            # "a" / "I" are variables only when they touch an operator: "a - b = 2".
            prev_w = words[i - 1][0] if i > 0 else ""
            next_w = words[i + 1][0] if i + 1 < len(words) else ""
            mathy = bool(_OPERATOR_EDGE.search(prev_w) or _OPERATOR_EDGE.search(next_w))
        if mathy:
            current.append(word)
            if ends:
                spans.append(" ".join(current))
                current = []
        else:
            if current:
                spans.append(" ".join(current))
            current = []
    if current:
        spans.append(" ".join(current))
    return [s for s in (_balance(s) for s in spans) if s]


@dataclass
class Chain:
    """``sides[0] = sides[1] = ...`` as written in one step of the answer."""

    sides: list[str]
    step: int  # index of the step (line / sentence) it came from
    text: str
    approximate: list[bool] = field(default_factory=list)


def _steps_with_paragraphs(answer: str) -> list[tuple[str, int]]:
    """Steps of a normalized answer, each with the index of the paragraph (blank-line block) it is in."""
    parts = re.split(r"(\n\s*)", answer)
    lines: list[tuple[str, int]] = []
    paragraph = 0
    for i, part in enumerate(parts):
        if i % 2:
            paragraph += part.count("\n") >= 2
        else:
            lines.append((part, paragraph))
    # "1. ...", "2. ..." is a numbered list only if there are several such lines; a lone
    # "84. I'm fairly confident" is a bare answer followed by a sentence.
    numbered_list = sum(1 for ln, _ in lines if _NUMBERED_MARKER.match(ln)) >= 2
    steps: list[tuple[str, int]] = []
    for line, para in lines:
        line = _LIST_MARKER.sub("", line)
        if numbered_list:
            line = _NUMBERED_MARKER.sub("", line)
        line = line.strip()
        if not line:
            continue
        for piece in re.split(r"\s*(?:->|=>|;)\s*", line):
            # Sentence boundaries: a period/!/? followed by whitespace (never a decimal point).
            for sentence in re.split(r"(?<=[.!?])\s+(?=\S)", piece):
                sentence = sentence.strip()
                if sentence:
                    steps.append((sentence, para))
    return steps


def split_steps(answer: str) -> list[str]:
    """Split a normalized answer into steps (lines, arrows, sentences)."""
    return [s for s, _ in _steps_with_paragraphs(answer)]


def step_paragraphs(answer: str) -> list[str]:
    """For each step of ``split_steps(answer)``, the full text of the paragraph it belongs to."""
    steps = _steps_with_paragraphs(answer)
    blocks: dict[int, list[str]] = {}
    for text, para in steps:
        blocks.setdefault(para, []).append(text)
    return [" ".join(blocks[para]) for _, para in steps]


# A number that is not a percentage ("100% sure"), a relation, infinity, or a DNE claim.
_MATH_ANSWER = re.compile(r"(?<![\d.])\d+(?:\.\d+)?(?!\s*%|\d)|=|\boo\b|does not exist|\bDNE\b|undefined|[a-z]\^")
_CONCLUSION_CLAIM = re.compile(
    r"[=\d]|\boo\b|does not exist|\bDNE\b|no\s+(?:real\s+)?solutions?|all\s+real|infinitely\s+many", re.I
)
_INTERVAL_PHRASE = re.compile(r"\b(?:from|between)\s+\S+\s+(?:to|and)\s+[^\s=]+", re.I)
_CHECK_STEP = re.compile(r"^\W*(?:check|verify|verification|checking|plugging|substituting)\b", re.I)


def extract_chains(answer: str, normalized: bool = False) -> list[Chain]:
    text = answer if normalized else normalize_text(answer)
    chains: list[Chain] = []
    for idx, step in enumerate(split_steps(text)):
        # "from 0 to 1 = 1/3": interval phrases are not part of the relation that follows.
        step = _INTERVAL_PHRASE.sub(" ; ", step)
        for span in extract_math_spans(step):
            if not _REL_RE.search(span):
                continue
            parts = _REL_RE.split(span)
            sides = [p.strip() for p in parts[0::2]]
            ops = parts[1::2]
            while sides and not sides[0]:
                sides, ops = sides[1:], ops[1:]
            while sides and not sides[-1]:
                sides, ops = sides[:-1], ops[:-1]
            if len(sides) < 2 or any(not s for s in sides):
                continue
            chains.append(Chain(sides=sides, step=idx, text=span, approximate=[o == "≈" for o in ops]))
    return chains


# ---------------------------------------------------------------------------
# Final answer
# ---------------------------------------------------------------------------

# Each pattern matches the *head* of a final statement; the claim is the text after the last head.
_FINAL_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("final_answer", re.compile(r"final\s+answer\s*(?:is|:|=|-)?\s*:?\s*", re.I)),
    ("answer", re.compile(r"\banswer\s*(?:is|:|=)\s*:?\s*", re.I)),
    ("solution", re.compile(r"\b(?:solutions?|roots?|zeros?)\s+(?:is|are|=)\s*:?\s*", re.I)),
    (
        "named_result",
        re.compile(
            r"\b(?:derivative|antiderivative|integral|limit|value|result|simplified\s+\w+)\b"
            r"(?:\s+of\s+[^.]*?)?\s+(?:is|equals|=|becomes)\s*:?\s*",
            re.I,
        ),
    ),
    (
        "conclusion",
        re.compile(
            r"\b(?:therefore|thus|hence|so|giving|gives|we\s+get|(?:which|this|that)\s+(?:means|gives|implies)|meaning)\b\s*,?\s*(?:that\s+)?",
            re.I,
        ),
    ),
]

_REGION_CUT = re.compile(
    r"(?<!\d)\.(?=\s|$)|\.(?=\s+[A-Z])|[!?](?=\s|$)|\s+(?:because|since|which|as\s+(?:shown|expected|required)|"
    r"and\s+(?:we|this|that|it)|but|check|verify|plugging)\b|\n",
    re.I,
)


@dataclass
class FinalRegion:
    text: str
    source: str  # boxed | final_answer | answer | ... | last_relation | last_line


def _cut_region(region: str) -> str:
    m = _REGION_CUT.search(region)
    return (region[: m.start()] if m else region).strip()


def extract_final_region(answer: str, target_vars: frozenset[str] = frozenset()) -> FinalRegion | None:
    """Locate the text where the answer states its final claim.

    ``target_vars`` (the unknowns of an equation problem) lets the last-relation fallback
    prefer ``x = ...`` over a trailing verification line such as ``Check: 2(6) + 5 = 17``.
    """
    boxed = extract_boxed(answer)
    if boxed:
        return FinalRegion(normalize_text(boxed), "boxed")
    text = normalize_text(answer)
    if not text:
        return None
    for name, pattern in _FINAL_PATTERNS:
        matches = list(pattern.finditer(text))
        # Only trust "so/thus" conclusions that contain a relation or a number.
        for m in reversed(matches):
            line_end = text.find("\n", m.end())
            region = _cut_region(text[m.end() : line_end if line_end != -1 else len(text)])
            if not region:
                continue
            if name == "conclusion":
                if not _CONCLUSION_CLAIM.search(region):
                    continue
                # A weak head ("so du = 4 dx") is not final if later steps still derive results.
                later = split_steps(text[m.end() + len(region) :])
                if any("=" in s and not _CHECK_STEP.match(s) for s in later):
                    continue
            return FinalRegion(region, name)
    chains = extract_chains(text, normalized=True)
    if chains:
        steps = split_steps(text)
        candidates = [c for c in chains if not _CHECK_STEP.match(steps[c.step])] or chains
        # Side conditions ("for x != 2", "x > 0") are not claims.
        candidates = [c for c in candidates if not re.search(r"!=|≠|<|>", c.text)] or candidates
        if target_vars:
            assigned = [c for c in candidates if c.sides[0].strip() in target_vars or c.sides[-1].strip() in target_vars]
            candidates = assigned or candidates
        last = candidates[-1]
        steps_all = split_steps(text)
        tail = steps_all[-1] if steps_all else ""
        if (
            len(steps_all) - 1 > max(c.step for c in chains)
            and _MATH_ANSWER.search(tail)
            and not _CHECK_STEP.match(tail)
            and extract_math_spans(tail)
        ):
            # "... -> -9 - 16 = -25 -> 25": a bare final answer after the last relation.
            return FinalRegion(_cut_region(tail) or tail, "last_step")
        # For equations, use every assignment in the step, so "x = 12 or x = -12" keeps both roots.
        same_step = [
            c.text for c in chains if c.step == last.step and target_vars and (c.sides[0].strip() in target_vars or c.sides[-1].strip() in target_vars)
        ]
        return FinalRegion(" or ".join(same_step) if len(same_step) > 1 else last.text, "last_relation")
    # No relation anywhere: the last step that contains a number, an expression or a DNE claim.
    steps = split_steps(text)
    informative = [s for s in steps if _MATH_ANSWER.search(s) and not _CHECK_STEP.match(s)]
    if informative or steps:
        tail = (informative or steps)[-1]
        return FinalRegion(_cut_region(tail) or tail, "last_line")
    return None


_DNE_RE = re.compile(r"does\s*n[o']t\s+exist|\bDNE\b|\bundefined\b|no\s+limit", re.I)


def claims_dne(region_text: str) -> bool:
    return bool(_DNE_RE.search(region_text))


def candidate_expressions(region_text: str) -> list[str]:
    """Math spans in the final region, most specific first."""
    spans = extract_math_spans(region_text)
    return [s for s in spans if s]
