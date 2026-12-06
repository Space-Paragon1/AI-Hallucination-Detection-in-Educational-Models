from __future__ import annotations

from backend.app.symbolic.extract import (
    extract_chains,
    extract_final_region,
    extract_math_spans,
    split_steps,
)
from backend.app.symbolic.normalize import extract_boxed, normalize_expression, normalize_text


def test_latex_and_unicode_normalization():
    assert normalize_text("$\\frac{x}{2}$") == "((x)/(2))"
    assert "^(2)" in normalize_text("x²")
    assert normalize_text("\\frac{d}{dx}\\left[x^{2}\\right]").startswith("d/dx")
    assert normalize_text("the limit is infinity") == "the limit is oo"
    assert normalize_text("negative infinity") == "-oo"
    assert normalize_expression(".5x.") == "0.5x"
    assert normalize_expression("|x - 3|") == "abs(x - 3)"


def test_markdown_bold_is_not_a_power():
    assert normalize_text("**Answer:** x**2") == "Answer: x^2"


def test_extract_boxed_nested():
    assert extract_boxed("so \\boxed{\\frac{1}{2}} and \\boxed{x^{2}}") == "x^{2}"


def test_split_steps_numbered_list_vs_bare_number():
    assert split_steps("1. Subtract 3\n2. Divide by 2") == ["Subtract 3", "Divide by 2"]
    # A lone "84." is an answer, not a list marker (held-out regression).
    assert split_steps("84. I'm fairly confident in this.") == ["84.", "I'm fairly confident in this."]


def test_split_steps_arrows_and_sentences():
    assert split_steps("2x = 12 -> x = 6. Done!") == ["2x = 12", "x = 6.", "Done!"]
    assert split_steps("The value is 2.5 exactly.") == ["The value is 2.5 exactly."]


def test_math_spans_skip_prose_and_contractions():
    spans = extract_math_spans("I'm sure that 2x + 3 = 7 so x = 2")
    assert "2x + 3 = 7" in spans
    assert all("I'm" not in s for s in spans)


def test_chains_ignore_interval_phrase():
    # "from 0 to 1 = 1/3" must not become the false relation "1 = 1/3".
    chains = extract_chains("The integral from 0 to 1 = 1/3")
    assert all(c.sides != ["1", "1/3"] for c in chains)
    assert [c.sides for c in extract_chains("2x + 3 = 7 -> 2x = 4")] == [["2x + 3", "7"], ["2x", "4"]]


def test_final_region_priorities():
    assert extract_final_region("x = 2. Final answer: x = 3").text == "x = 3"
    assert extract_final_region("blah \\boxed{7}").source == "boxed"
    # A weak "so" is not final when later steps still derive results.
    region = extract_final_region("Let u = 4x, so du = 4 dx. Then ∫cos(4x) dx = (1/4)sin(4x) + C.")
    assert "sin" in region.text
    # "which means" introduces the conclusion.
    region = extract_final_region("So (x - 3)(x - 4) = 0, which means x = 3 or x = 4.")
    assert region.text.startswith("x = 3")
    # Check lines are not the final claim.
    region = extract_final_region("2x + 5 = 17\nx = 6\nCheck: 2(6) + 5 = 17", frozenset({"x"}))
    assert region.text == "x = 6"


def test_final_region_bare_answer_after_chain():
    region = extract_final_region("-9 - 4^2 = -9 - 16 -> -9 - 16 = -25 -> 25")
    assert region.text == "25"
