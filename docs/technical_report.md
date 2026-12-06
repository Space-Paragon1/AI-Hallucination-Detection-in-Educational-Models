# Hallucination Guard: verifying AI math tutor answers with symbolic evidence and calibrated risk

*Technical report, v1.0.0*

## Abstract

AI tutors produce fluent, confident solutions that are sometimes wrong. A wrong final answer is the
obvious failure. Invalid reasoning that happens to reach a correct answer, a missing root, or a false
"the limit does not exist" are harder to see and just as harmful to a learner. We describe Hallucination
Guard, a service that re-solves the posed problem with a computer algebra system, checks the tutor's
final claim *and every intermediate step*, and combines that evidence with a small calibrated model into
a probability of hallucination. The symbolic verdict bounds the model, so a proof cannot be overruled.
On HG-Bench, a new procedurally generated benchmark with problem-disjoint and out-of-distribution
splits, the system blocks 99.8% (in distribution) and 99.9% (unseen problem families and style) of
hallucinated answers without blocking any correct answer. The previous version of the system, which
reported AUROC 1.000 on a leaky split, scores AUROC 0.48 to 0.50 on the same data. On 72 hand-written
tutor answers that include out-of-scope problems, recall is 81.8% with no correct answer blocked; every
miss is an out-of-scope problem routed to human review.

## 1. Problem

Given a question *q* posed to a tutor model and its answer *a*, decide whether *a* is **hallucinated**:
its final result is wrong, or one of its steps is mathematically invalid. Output an action (allow,
review, block) suited to the student's level, plus evidence a teacher can act on: the verified answer
and the first invalid step.

Two properties matter beyond accuracy. **Calibration**: the risk should mean what it says, because
thresholds are set by educators per level. **Asymmetric errors**: allowing a wrong answer teaches
something false, while blocking a correct one costs trust and time.

## 2. Approach

### 2.1 Verification

Text is normalized (Unicode, LaTeX, Markdown) and parsed by a whitelisting parser that never evaluates
code (§2.4). The question is mapped to a problem type (linear and quadratic equations in any variable,
2×2 linear systems, arithmetic, expansion and simplification, derivatives of any order, indefinite and
definite integrals, and limits) and solved with SymPy.

**Final answer.** The claim is located (`\boxed{}` > "final answer" > "answer is" > named result >
conclusion phrases > last relation > last informative step). Equations are compared by **real solution
sets**, which detects wrong, missing and extraneous roots as well as "no solution" and "all reals".
Antiderivatives are verified by differentiation (a missing `+ C` is a warning). Limits handle ±∞,
removable singularities and true non-existence (unequal one-sided limits).

**Steps.** For equations, the solution set is tracked through the chain of equations the answer
writes. A step that changes it is invalid (`2x = 12 → x = 8`); one that loses solutions (`x = 2` from
`(x − 2)(x − 3) = 0`) is reported as lost; disjunctions are grouped; squaring that adds solutions is a
warning; and a later step that returns to the correct set is accepted. For expressions, every adjacent
pair in a chain must be equal, tested by randomized numeric evaluation at 12 points with a symbolic
fallback. Pure arithmetic claims (`18 ÷ 3 = 5`), `d/dx[…]` operators, and `∫ f dx = F` claims (checked
by differentiating *F*) are verified in place.

The result is a verdict: `correct`, `incorrect` (final claim contradicted), `flawed_reasoning`
(final claim right, a step wrong) or `unverified`.

### 2.2 Calibrated risk with evidence bounds

A logistic regression over 12 verifier features and 9 surface-text features, calibrated with isotonic
regression on held-out dev data, estimates P(hallucinated). The verdict then clips it:

| verdict | bounds | reason |
|---|---|---|
| incorrect | [0.90, 1] | proven wrong |
| flawed_reasoning | [0.60, 1] | proven invalid step |
| correct | [0, 0.25] | final claim proven, no step failed |
| unverified | [0.50, 1] | no proof either way: never rated more likely right than wrong |

**Verifier dropout.** Every training row is duplicated with its evidence masked, so the model learns
how to behave when verification fails instead of extrapolating to a region it never saw.

The student level changes only the thresholds (review/block: Pre-Algebra 0.30/0.60 up to Calculus
0.45/0.75), never the risk. v0.2 adjusted both, which made its score uninterpretable.

### 2.3 Explanations

Each response carries the checks (expected versus observed), a per-step status, the verified answer, a
one-sentence instruction for the tutoring system, and the exact logit contribution of each feature.

### 2.4 Safety and robustness

The parser admits a fixed character set, splits identifiers into whitelisted functions, constants and
single-letter symbols, evaluates in an empty-builtins namespace, and rejects trees with large exponents,
long literals or too many nodes *before* evaluation. Verification runs in a pool of worker processes
with a 5-second deadline. On a timeout the workers are killed and recreated, and the request returns
`unverified`. Inputs are size-limited at the API.

## 3. HG-Bench

Nine problem families, 33 misconception-based error types injected into the solution process (so that
later steps are consistent with the error), and six surface styles. Hedges and confidence phrases are
attached independently of the label, so tone is not a shortcut. Splits are disjoint by problem; `system`
and `limit` problems and the `chatty` Markdown style occur only in the OOD splits. Sizes: train 2,498,
dev 834, dev_ood 490, test 830, test_ood 1,405 answers. A 72-item hand-written challenge set adds
realistic phrasing and out-of-scope problems. See the [datasheet](dataset.md).

Protocol: verifier development used train, dev and dev_ood only. Test and test_ood were evaluated
once, and that frozen run is reported here.

## 4. Results

Share of answers blocked at the deployed thresholds (block rate on hallucinated / on correct answers),
with AUROC. 95% cluster-bootstrap CIs are in [results.md](results.md).

| System | Test | Test-OOD | Challenge |
|---|---|---|---|
| v0.2 | 39.6% / 39.7% (0.50) | 18.4% / 18.2% (0.48) | 69.7% / 53.8% (0.65) |
| Text-only classifier | 3.1% / 2.4% (0.53) | 22.5% / 22.9% (0.51) | 0% / 0% (0.43) |
| Final-answer check only | 80.9% / 0% (0.91) | 92.4% / 0% (0.96) | 66.7% / 0% (0.90) |
| Verifiers only | 99.8% / 0% (1.00) | 99.9% / 0% (0.999) | 81.8% / 0% (0.99) |
| **v1 hybrid** | **99.8% / 0% (1.00)** | **99.9% / 0% (0.999)** | **81.8% / 0% (0.99)** |

**Findings.**

1. *The previous evaluation was invalid.* v0.2 is at chance on unseen problems. Its errors are not
   in one direction: it blocks correct and hallucinated answers at the same rate.
2. *Tone does not reveal errors.* With hedging decorrelated from correctness, surface features carry
   no signal (AUROC 0.43 to 0.53). The detectable signal is in the mathematics.
3. *Step checking is necessary.* Without it, recall falls by 7 to 19 points, because answers that reach
   a correct result through invalid steps (`invalid_step_correct_final`) are invisible to a
   final-answer check.
4. *The model adds calibration, not discrimination.* Verifiers alone already rank perfectly in scope.
   The model and its evidence bounds reduce ECE from 0.056 to 0.069 (fixed priors) down to 0.009 to 0.010,
   and give a defined behaviour (risk ≈ 0.5, review) when evidence is missing.
5. *It generalizes to unseen families and style.* Systems, limits and chatty Markdown were never used
   in training. Recall there is 99.9%; the one miss is analysed below.
6. *Scope is the binding constraint.* On the challenge set every hallucination in a supported problem
   type is caught. The 6 misses are word problems, an inequality, geometry and a primality question,
   all routed to review rather than allowed.

End-to-end latency is 9 ms at the median and 21 ms at p95 (single requests, 2 worker processes,
Apple-silicon laptop).

## 5. Failure analysis (held-out)

The frozen run had three errors in 2,235 synthetic answers:

- two terse answers of the form `84. I'm fairly confident in this.`, where the number was parsed as a
  list marker (one wrong answer unverified, one correct answer sent to review);
- one chatty answer whose step `d/dx[x] = x` went unchecked, because sides that are a bare letter were
  treated as labels.

Both were fixed after the freeze, along with four issues found while writing unit tests. Post-fix numbers
are reported separately in [results.md](results.md) and are not held-out estimates.

## 6. Limitations and next steps

- **Synthetic evaluation.** The benchmark's error model was written by the same developers as the
  verifiers. Production tutor errors include misreadings, unit mistakes and word-problem reasoning,
  none of which HG-Bench contains. The most valuable next step is a teacher-labelled sample of real
  tutor outputs. The feedback endpoint and the retraining script, which separates verifier/teacher
  disagreements for triage, exist to collect it.
- **Scope.** Word problems need semantic parsing of the question. A promising extension is an LLM that
  translates the problem into a formal specification, which the existing verifiers then check, so the
  LLM is never trusted to *judge* correctness itself. Inequalities and trigonometric equations need
  interval and periodic solution sets.
- **Extraction.** Locating the final claim is heuristic. Failures are conservative (`unverified`,
  never `correct`) but cost recall.

## References

- Cobbe et al. (2021). *Training Verifiers to Solve Math Word Problems* (GSM8K).
- Gebru et al. (2021). *Datasheets for Datasets*.
- Guo et al. (2017). *On Calibration of Modern Neural Networks*.
- Hendrycks et al. (2021). *Measuring Mathematical Problem Solving with the MATH Dataset*.
- Lightman et al. (2023). *Let's Verify Step by Step*.
- Meurer et al. (2017). *SymPy: symbolic computing in Python*.
- Mitchell et al. (2019). *Model Cards for Model Reporting*.
- Zadrozny & Elkan (2002). *Transforming Classifier Scores into Accurate Multiclass Probability Estimates*.
