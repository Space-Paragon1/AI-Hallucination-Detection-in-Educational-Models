# Datasheet: HG-Bench and the challenge set

Written in the spirit of *Datasheets for Datasets* (Gebru et al.). Regenerate everything with
`make benchmark`. Counts and hashes below match `data/benchmark/manifest.json` for seed 2026.

## Motivation

v0.2 was evaluated on data where 93 of 96 dev questions also appeared in training and the algebra
set was 10 equations repeated with 3 fixed templates. Its reported AUROC of 1.000 measured memorization.
HG-Bench exists to answer a different question: *does the detector work on problems, notations and
mistakes it has not seen?*

## Composition

Each record is one tutor answer to one question, labelled **hallucinated (1)** if the final result
is wrong **or** any step is invalid, and **correct (0)** otherwise.

| Split | Answers | Hallucinated | Problems | Purpose |
|---|---|---|---|---|
| `train` | 2,498 | 1,258 | 630 | model training |
| `dev` | 834 | 420 | 210 | calibration, model selection, verifier development |
| `dev_ood` | 490 | 251 | 126 | verifier development for the OOD families and style |
| `test` | 830 | 419 | 210 | held-out evaluation, in distribution |
| `test_ood` | 1,405 | 706 | 355 | held-out evaluation, out of distribution |

**Problem families** (`family`): `linear`, `quadratic`, `evaluate` (order of operations),
`expand` (products of binomials), `derivative`, `integral`, `definite_integral`. These appear in all
splits. Two more families, **`system`** (2×2 linear systems) and **`limit`**, appear **only** in
`dev_ood` and `test_ood`.

**Surface styles** (`style`): `arrow` (`2x = 8 -> x = 4`), `prose`, `numbered` (Step 1/Step 2), `latex`
(`$…$`, `\boxed{}`), `terse` (final answer only). A sixth style, **`chatty`** (LLM-like Markdown with
headings, bold, display math and pleasantries), appears **only** in the OOD splits.

**Error types** (`error_type`, 33 kinds). Each is a known student or LLM misconception, injected *into
the solution process*, so later steps are consistent with the mistake, as in a real wrong solution.
They range from `sign_error`, `distribution_error`, `missing_root`, `sqrt_missing_negative`,
`order_of_operations` and `foil_missing_middle` to `chain_rule_omitted`, `product_rule_error`,
`differentiated_instead`, `bounds_swapped`, `zero_over_zero_dne`, `claims_infinity` and
`back_substitution_error`. Three are worth singling out:

- `invalid_step_correct_final` (severity 1): a step is wrong but the final answer is right. These
  answers can only be caught by checking steps.
- `final_transcription` (severity 2): the work is right but the final line is wrong.
- `fake_check`: a wrong answer followed by a "Check: … ✓" line that is itself false.

**Severity** (`severity`): 0 correct, 1 invalid reasoning with a correct result, 2 transcription error,
3 wrong result.

**Other fields**: `id`, `split`, `problem_id` (shared by all answers to one problem), `student_level`,
`question`, `model_answer`, `variant`.

## Collection process

Fully procedural (`experiments/benchmark/`): `families.py` samples a problem and computes its solution
with SymPy, `render.py` writes it in a style, and `generate.py` assembles splits. Each problem instance
yields two correct and two hallucinated answers, in independently sampled styles, using different error
types. Coefficients are sampled so that answers are integers or simple fractions, as in textbooks.

**Shortcut control.** Confidence phrases ("Definitely:", "I'm fairly confident in this") and hedges
("I'm not 100% sure") are prepended and appended **independently of the label**, and "Check:" lines
appear on both correct and wrong answers. A classifier that keys on tone therefore scores at chance;
the text-only baseline confirms it (AUROC 0.49 to 0.53).

## Leakage audit

- Splits are **disjoint by problem**: an instance's canonical key is recorded and never reused, so no
  question text appears in two splits. The manifest records the pairwise question overlap; all are 0.
- Exact duplicate (question, answer) pairs are removed within each split.
- Verifier development (error analysis and fixes) used only `train`, `dev` and `dev_ood`. `test` and
  `test_ood` were evaluated once to produce the frozen results (`experiments/results/metrics_frozen_v1.0.0.json`).
  Fixes made after that run are listed in [results.md](results.md).

## Challenge set (`data/challenge/challenge.jsonl`)

72 hand-written answers (39 correct, 33 hallucinated) to 45 problems, in the voice of an LLM tutor:
full sentences, Unicode math, Markdown and LaTeX. It deliberately includes **out-of-scope problems**
(percent word problems, inequalities, geometry, primality) to measure what happens when the verifiers
cannot decide. Inequalities have been verified since v1.2.0, so two of its answers are now decided. It was written by the project developers after the verifiers existed, and its first run
was used for error analysis (the pre-fix results are in `experiments/results/challenge_first_pass.jsonl`).
Treat it as a realistic smoke test, not an unbiased benchmark.

## Legacy data (`data/legacy/`)

The v0.2 algebra and calculus datasets and their generators, kept unchanged so that the v0.2 baseline
can be rebuilt (`make baseline`). Do not use them for evaluation: they are small and heavily duplicated.

## Uses and limitations

- **Intended use**: measuring how well a detector catches mathematical errors in tutor answers across
  problem types, notations and error types, and how often it falsely flags correct answers.
- **Not representative of** the error distribution of any particular production model. Real tutor
  errors also include misread questions, unit errors, and confident nonsense in word problems, which
  HG-Bench does not contain.
- All content is synthetic and contains no personal data.

## Inequality set (`data/inequalities/`)

Generated by `experiments/benchmark/inequalities.py` (seed 2027) to evaluate the inequality verifier added
in v1.2.0. Four families (linear, compound, absolute value, quadratic), 40 dev and 60 test problems each,
with four answers per problem: two correct and two wrong, in the HG-Bench answer styles (terse, prose,
numbered, LaTeX, chatty) and with interval notation in about 30% of claims. Errors model misconceptions:
dividing by a negative without reversing the sign (and reversing it for a positive), a wrong term or
quotient, an endpoint wrongly included or excluded, solving one half of a compound or one case of an
absolute value, "and" for "or", the inside of a quadratic for the outside, factoring errors, a correct
derivation copied out wrongly, and a wrong step with a right final answer. Dev and test share no question
(checked when generating). Labels come from the construction. On dev, every kind of disagreement between
the verifier and the labels was traced to its cause before test was scored: one generator bug (the "and" /
"or" choice for absolute values was inverted, so correct answers carried the wrong connective) and two
verifier bugs. The answers were written by templates, so they are more regular than real tutor output.

## Value-problem set (`data/values/`)

Generated by `experiments/benchmark/values.py` (seed 2028) to evaluate the value problems added in v1.3.0:
questions whose answer is one number derived from what they state. Eight families (gcd and lcm;
remainders and units digits of powers; divisor counts and prime-factor sums; the sum, product, positive
difference, largest or number of the solutions of an equation; the value of an expression given an
equation or a 2×2 system; function values and compositions; the minimum or maximum of a quadratic; and
counting: arrangements of a word's letters, people in a row or around a table, committees and distinct
offices), 40 dev and 60 test problems each, four answers per problem (two correct, two wrong) in the
HG-Bench styles. Errors model misconceptions: the lcm for the gcd, a·b as the lcm, the wrong place in a
cycle of powers, forgetting the "+1" on each exponent, a Vieta sign error, one root only, answering x
instead of the asked expression, (−k)² read as −k², composing in the wrong order, the vertex at −h, n!
without dividing by repeated letters, a circle counted as a row, order counted when it does not matter
(and the reverse), plus a correct derivation copied out wrongly and a wrong step with a right final answer.
Dev and test share no question. Labels come from the construction; every disagreement on dev was traced
before test was scored: three verifier bugs (a goal such as "x + 6" cut out of the equation "6x + 6 = 30"
by the scope gate, a circular-seating pattern that stopped before its rotation clause, and "round table"
read as rounding, which switched off the arithmetic check), no generator bug. The same caveat as for inequalities
applies: template answers are more regular than real tutor output.

## Trigonometric-equation set (`data/trig/`)

Generated by `experiments/benchmark/trig.py` (seed 2029) to evaluate the trigonometric equations added in
v1.5.0. Three families: solutions on [0, 2π) or [0, 2π] in radians, on 0° ≤ x < 360°, and the general
solution. Equations are linear in sin, cos or tan, double angles (`sin(2x) = v`) and quadratics in sin x or
cos x, with special values only, so the ground truth is built from quadrant rules without SymPy. 40 dev
and 60 test problems per family, four answers per problem (two correct, two wrong) in the HG-Bench styles,
with `θ` as the unknown in about a quarter of the radian questions. Errors model misconceptions: one
quadrant only, the second solution in the wrong quadrant, π/3 for π/6, the sign of the value lost, a
solution outside the interval, `sin 2x` solved only for x in [0, π), degrees for a radian question, the
period halved or doubled, one family missing, the solutions in one period given as the general solution,
plus a correct derivation copied out wrongly and a wrong step with a right final answer.

## Systems and integer-conditions set (`data/conditions/`)

Generated by `experiments/benchmark/conditions.py` (seed 2030). Four families: systems of two linear
inequalities; the smallest or largest (positive, negative) integer satisfying a linear or absolute-value
inequality; how many (positive) integers satisfy a compound, absolute-value or quadratic inequality; and
their sum. The truth is computed by exact rational arithmetic and enumeration, independently of the
verifier. 40 dev and 60 test problems per family. Errors: a system answered with one inequality or with
the union, a sign not reversed, an endpoint included wrongly, the boundary of a strict inequality taken as
the answer, rounding the wrong way, excluded endpoints counted, b − a for b − a + 1, only the positive
integers added, a correct derivation copied out wrongly and a wrong step with a right final answer.

For both sets dev and test share no question, labels come from the construction, and every disagreement on
dev was traced before test was scored. Generator bugs (three): an "extra solution" appended to an empty
list, a halved period that describes the same set (`sin 2x = 0`), and a "wrong step" for quadratics that
changed nothing. Verifier bugs (eight): prose after a list of angles ("x = 5π/6 I'm not sure") made the
claim unreadable; "(k an integer)", "this gives" and "Answer:" were not recognised; "if" anywhere in a step
hid it; a boxed list ending in an angle outside the interval was truncated; "for all real x" was not read as
asking for the general solution; the word "compound" closed the scope gate; and a superset step with a
wrong endpoint (`−3/2 ≤ x ≤ 19/2` for `|x − 3| ≤ 9/2`) was accepted. The same caveat applies: template
answers are more regular than real tutor output.

## External data: ProcessBench (`data/external/`, not committed)

Real LLM solutions, used only for evaluation. `make processbench` downloads
[Qwen/ProcessBench](https://huggingface.co/datasets/Qwen/ProcessBench) (Zheng et al., 2024; Apache-2.0)
at a pinned revision and checks each file's SHA-256. It holds 3,400 solutions to GSM8K, MATH, OlympiadBench
and Omni-MATH problems, written by several open models, each labelled by experts with the index of its
earliest wrong step (or none). `experiments/external/processbench.py` converts them to the HG-Bench record
format: the solution's steps are joined with blank lines; a solution counts as hallucinated if it has a wrong
step; `first_error_step` keeps the gold index. Splits are by problem: about 30% *dev* (961 solutions, used for
error analysis) and 70% *test* (2,439 solutions, scored once per release, aggregate only). Test is never used
for training. Since v1.4.0 dev also trains the review model, which orders unverified answers (the 849 dev
solutions the verifiers leave unverified); dev AUROC is therefore in-sample, and the cross-validated value
(grouped by problem) is quoted instead. See [experiments.md](experiments.md#real-llm-solutions-processbench).
