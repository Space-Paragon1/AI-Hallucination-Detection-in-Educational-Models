# Hallucination Guard: verifying AI math tutor answers with symbolic evidence and calibrated risk

*Technical report, v1.11.0*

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
miss is an out-of-scope problem routed to human review. On 2,439 held-out real LLM solutions to competition
problems (ProcessBench), the scope is the limit: the guard decides 10.6% of solutions and blocks 10.6% of
wrong ones; 87.1% of its error verdicts are right, 3.0% of correct solutions are blocked, and three wrong
solutions in 2,439 are labelled correct (most likely a right final number after a wrong step). A second small model,
trained on real solutions, orders the answers it cannot decide for review (AUROC 0.57 → 0.76).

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
definite integrals, limits, and, added in later releases, inequalities and their systems, value problems
and trigonometric equations) and solved with SymPy.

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

**Scope gate.** A question is mapped to a problem type only if every word in it belongs to that type's
instructions (`solve`, `for`, `find the derivative of`, …). "Find the sum of the positive solutions of …"
is therefore not reduced to "solve …", which would check the answer against the wrong question. Questions
that fail the gate are `unknown`.

**Arithmetic in any problem.** For an `unknown` problem only purely numeric claims are checked
(`12 × 7 = 74`, `C(10, 3) = 130`, `5! = 100`). Real solutions write many numeric relations that are not
assertions, so a claim is skipped when its sentence marks it false, tests a hypothesis or a substitution,
works modulo *n* or rounds; when a side contains a letter, starts with an operator, is cut off by prose,
or has an ambiguous division (`4√3 / 6√3`); and when an integer equals the floor or ceiling of the exact
value (integer division in prose). Decimals get a 0.1% relative tolerance. Factorials, binomials, gcd,
lcm, floor and ceiling are supported, with argument caps checked before evaluation.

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
| unverified | [0.50, 0.59] | no proof either way: always reviewed, never allowed or blocked |

The `unverified` band sits above every review threshold (≤ 0.45) and below every block threshold
(≥ 0.60). v1.0.0 used [0.50, 1]; on real solutions the model, trained on synthetic text, extrapolated to
about 0.8 and blocked most unverifiable answers, correct or not (§6).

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

## 6. Real LLM solutions (ProcessBench)

ProcessBench (Zheng et al., 2024) contains 3,400 solutions generated by real LLMs for GSM8K, MATH,
OlympiadBench and Omni-MATH problems, with an expert label for the earliest wrong step. We split it by
problem (hash of the normalized question): 961 solutions for dev, 2,439 for test. All changes in v1.1.0
were made by error analysis on dev; test was scored once afterwards and frozen
(`experiments/results/processbench_pb_test_v1.1.0.json`).

| Held-out test | v1.0.0 | v1.1.0 |
|---|---|---|
| Solutions decided by the verifiers | 17.4% | 7.8% |
| Error verdicts that are right | 64.3% | 88.2% |
| Correct solutions blocked | 54.0% | 2.3% |
| Wrong solutions blocked | 65.2% | 8.9% |
| Wrong solutions labelled `correct` | 4 | 0 |
| AUROC | 0.558 | 0.562 |

v1.2.0 (inequalities and three small fixes made on dev) was scored the same way: error verdicts right
87.9%, correct solutions blocked 2.4%, wrong solutions blocked 9.1%, coverage 8.1%, none labelled `correct`
wrongly. No ProcessBench dev problem is a plain one-variable inequality, so the change is within noise.

v1.3.0 (value problems, §8) raised dev coverage from 8.8% to 11.0% with no new false alarm. On test:
coverage 8.1% → 9.4%, wrong solutions blocked 9.1% → 9.4%, error verdicts right 87.9% → 87.2%, correct
solutions blocked 2.4% → 2.6% (95% CI 1.5–4.0%), AUROC 0.564 → 0.573, and one wrong solution labelled
`correct`, the first since v1.0.0. Test solutions are not inspected, but dev has two solutions of the same
kind: the final number is right and a step is wrong (`y = √36 = 6`, which drops `y = −6`, for "the greatest
possible value of y³"). ProcessBench labels these wrong; the final-answer check cannot, and the value step
check (§8) only asks that a relation hold at *some* solution.

v1.5.0 (trigonometric equations, systems and integer conditions, §9) raised dev coverage from 11.0% to
11.7% with no new false alarm. On test: coverage 9.4% → 10.5%, wrong solutions blocked 9.4% → 10.5%,
error verdicts right 87.2% → 87.0%, correct solutions blocked 2.6% → 3.0% (95% CI 1.8–4.4%; 25 of 841),
AUROC 0.757 → 0.757, and three wrong solutions labelled `correct` (one before) of 63 approvals. More
coverage brings more of both: each newly decided problem adds right verdicts and a few wrong ones, at
roughly the rate of the problems decided before. The likely cause of the new approvals is the one above;
it is not confirmed, because test solutions are not inspected.

Three findings. First, the v1.0.0 scope was too generous: questions with conditions the verifier did not
model ("the largest solution", "a positive integer") were solved as if the condition were absent, and
numeric relations in prose were read as claims. Most v1.0.0 error verdicts on correct solutions came from
these two sources; the scope gate and the arithmetic guards (§2.1) remove them. Second, an unverified
answer must not be scored by a model trained on other data: v1.0.0's blocked errors (65.2%) came with
54.0% of correct solutions blocked, i.e. at random. Third, recall on real competition solutions is
limited by scope, not by the checks: most errors are in counting arguments, geometry and case analysis.
Dev reached 100% error-verdict precision and 0% correct solutions blocked; the drop to 88.2% and 2.3% on
test is the expected cost of developing on dev.

## 7. Inequalities

An inequality's truth is a set, so the verifier compares sets. The solution set over the reals comes from
`solveset`; the claim is read as relations (`x < 2`, `-1 < x ≤ 3`, `x ≠ 3`), unions ("or", `∪`), interval
notation, "no solution" or "all real numbers (except c)", and the two are compared as lists of intervals,
endpoint by endpoint. Comparing endpoints rather than sets makes the feedback specific: a claim with the
right endpoints and the wrong inequality is reported as a reversed sign (with "dividing by a negative
reverses the inequality sign" when the problem is linear); one with the right region and a wrong bracket
as a wrongly included or excluded endpoint. Rounded endpoints (`x > 0.333` for `3x − 1 > 0`) are accepted
to the precision written.

Steps are checked as sets as well. A linear inequality is transformed, never split, so each step with as
many relation signs as the problem must keep the solution set exactly: `-3x ≥ 6 → x ≥ -2` fails. A compound,
absolute-value or quadratic problem is split into cases or halves, so a step may be a subset of the
solution (a case) or a superset (one half of a compound), and only a step that is neither is wrong. A union
claims the solution or part of it, so it may not be a superset: `x − 2 < 3 or x − 2 > −3` for `|x − 2| < 3`
is the wrong connective. A step whose set is empty when the solution is not (`-2 > x ≥ 3`) is wrong.

The evaluation set (`data/inequalities/`, 640 dev and 960 test answers, disjoint by question) has four
families and errors that model known misconceptions. Development used dev only; the test split, scored once,
was decided and classified correctly in every case. Since the generator and the verifier were written
together, this is a specification test: it shows the verifier handles the intended forms and mistakes on
unseen problems and phrasings, not that it handles the ways real tutors write inequalities.

## 8. Value problems

Many questions ask for a number derived from what they state rather than for the solution itself: "the
sum of the solutions of (x + 3)² = 121", "the remainder when 2²⁰⁰⁵ is divided by 7", "if 3x + 7 = 22, what
is 2x − 1?". Before v1.3.0 these were out of scope by design: the scope gate refused to read "the sum of
the solutions" as "solve", since a verdict about the wrong question is worse than none. The `value` kind
computes the asked number exactly and compares the tutor's final number with it.

*Computing the value.* Number theory uses an integer evaluator written for the purpose (recursive
descent over `+ − × ^ ( ) !`, base-b literals such as `120301232₄`, no `eval`), with limits on factor
sizes (10¹⁸), exact bits (4,000), exponents and factorials, and modular exponentiation for remainders and
digits. Goals over solutions use the solution set (`solveset`); a goal is refused when it is ambiguous:
a repeated root ("the sum of the roots" may count it twice), or complex roots when the question does not
say "real". Goals that pick one solution (the largest, the positive integer) are not ambiguous. Extreme
values use SymPy's `maximum`/`minimum` on the stated interval, and are refused unless attained. Counting
covers only the textbook forms (arrangements of a word, n people in a row, around a table with rotations
equivalent, committees, distinct offices).

*Scope.* Each pattern consumes the words it understands, and the question is claimed only if what is left
is instructions ("express your answer in base 10"). So "the sum of the *positive* solutions", "seated
*adjacent*", or "if they must be of the same gender" are refused. Value parsing runs only when every
other kind has declined, so no earlier verdict changes.

*Reading the claim.* The claim is the last number in the final region. An assignment (`y = −2`) is a step
towards the value unless the goal is a variable's value, so "x = 1, y = −2, product = 2" claims 2, not −2.

*Steps.* A value solution mixes the question's conditions with derived quantities, so steps cannot be
tracked as transformations of one equation (`y³ = 216` is not equivalent to `y² = 36`). Two weaker checks
are made. Given polynomial equations, every relation among the unknowns must hold at one of their
solutions, complex ones included; for one unknown this is exact: `gcd(P, R)` has positive degree, where
`P = 0` is the equation and `R = 0` the relation. For a linear system the relation is evaluated at the
unique solution. And when the expression being optimised appears in a chain, every rewrite of it must
equal it (`x² − 6x + 11 = (x − 3)² + 3` fails). Lines that are hypothetical, substituted into or rejected
are skipped, as in the arithmetic check, and so are indexed unknowns (`x₁ + x₂ = 5`) and coefficients
(`c = −72`), which name something other than the unknown. These checks catch a wrong root anywhere in the
work, but not a dropped one: "holds at some solution" is true of `y = 6` when the solutions are ±6.

*Evaluation.* The generated set (`data/values/`, eight families, 1,278 dev and 1,920 test answers) has
errors modelled on misconceptions. On test, scored once, every answer is decided, no correct answer is
blocked and 98.4% of wrong answers are. The misses are wrong arithmetic inside "Substitute:" lines, which
the arithmetic check skips because on real solutions such lines are often trials. Like the inequality set,
this is a specification test; the real-world effect is the ProcessBench result in §6.

*School questions (v1.11.0).* The AI-labelled development answers ([teacher_study.md](teacher_study.md)) showed which everyday questions were
still unread. `symbolic/school.py` adds them under the same scope rule: sums and counts over a range, terms
and sums of arithmetic and geometric sequences, number bases, a trigonometric value from another one and the
quadrant, and words of k letters from a word with repeats (an exponential generating function). Three choices
matter. A range is computed with and without its ends and claimed only if both give the same number, since
"between 7 and 70" does not say. A trigonometric value is computed for every quadrant the question allows and
claimed only if they agree. A number in another base is compared digit by digit as a numeral: 5623 in base 7
is a right answer to "convert 2026", although 5623 ≠ 2026. Two checks of *form* were added, because an answer
can be equal to the question and still not answer it: a factored polynomial must have no factor that splits
further over the integers, and a rationalized fraction no root below. Where the form is debatable, such as a
common number left in a bracket, (2x − 2)(x − 2), the answer goes to a person. On the generated test set (1,676 answers,
scored once) every answer is judged rightly, a specification test like the others. On ProcessBench test three more
solutions are decided, all rightly; on the 74 held-out AI-labelled answers nothing changes, as none is of a new type.

## 9. Trigonometric equations, systems and integer conditions

**Periodic sets.** A trigonometric equation has infinitely many solutions, and tutors write them in many
equivalent ways: `π/6 + 2kπ or 5π/6 + 2kπ`, `(-1)^k π/6 + kπ`, `±2π/3 + 2kπ`, or a list on [0, 2π). The
verifier represents every such set as residues modulo a common period: SymPy's `solveset` gives the truth
as image sets `a + p·n`, each claimed family is read as `a + p·k` (or two of them for `(-1)^k` and `±`),
and both are lifted to the least common multiple of their periods, where equality is a comparison of finite
lists. Lists on an interval are the residues that fall inside it. The comparison names the mistake: a
missing family, a period too short (`kπ` where the truth needs `2kπ`, so the claim contains false
solutions) or too long, a solution outside the interval. When the question gives neither an interval nor
"the general solution", a correct partial list ("x = π/6" for "solve sin x = 1/2") is left unverified,
because whether one solution suffices is the question's convention, not a fact.

**Units.** A question is in degrees if it writes `°`, the word "degrees", or bounds such as 0 and 360
without π. In degrees the trigonometric arguments are scaled by π/180 and the equation is solved in
degrees; an answer that writes π, or a variable outside a trigonometric function, abstains. In radians,
an answer whose every angle matches the degree reading (`x = 30, 150` for `[0, 2π)`) is reported as degrees
written for radians. Arithmetic checks elsewhere read `°` the same way, and a numeric claim is false only
if it is false under every reading (`180° − 30° = 150°`, `sin 30 = 1/2`).

**Systems and integer conditions.** A system of inequalities is solved as the intersection; a step may
state one inequality's solution, several together, or (for a nonlinear one) a case or half of those. An
integer condition is a value problem whose number comes from the integer points of the solution set: the
smallest or largest integer, how many, their sum, optionally restricted to positive or negative integers.
A step that keeps those integers (`x > 5`, so `x ≥ 6`) is valid. A superset step must keep the solution's
own boundary points: `−3/2 ≤ x ≤ 19/2` for `|x − 3| ≤ 9/2` is not "one half of a compound" but a wrong
endpoint, a gap that the inequality set had not exercised.

**Evaluation.** Two generated sets (`data/trig/`, 480 dev and 720 test answers; `data/conditions/`, 630 dev
and 954 test answers) with misconception errors were used as before: dev until perfect, test once. Every
test answer is decided, no correct answer is blocked, and one wrong answer of 474 in the conditions set is
approved. Dev surfaced three generator bugs and eight verifier bugs, listed in the datasheet. These remain
specification tests; the real-world effect is the ProcessBench result in §6.

## 10. Ordering what cannot be verified

On real solutions nine answers in ten come back `unverified`, and their risk is held in [0.50, 0.59]:
review, never allow or block (§2.2). The position inside that band is still useful, because it can order
the review queue. Up to v1.3.0 it was the synthetic-data model's probability, clipped, and on ProcessBench
dev that put 614 of the 855 unverified solutions at the same value (0.59). Among them it ranked errors no
better than chance (AUROC 0.49).

v1.4.0 fits a second logistic regression on those 855 dev solutions (same 21 features, C = 0.3) and sets
the risk to `0.50 + 0.09 p`, with `p` its Platt-calibrated probability of an error. Because only the
position in the band changes, no verdict and no action can change, which the frozen test run confirms
(identical verdict counts). Every dev number comes from 5×5-fold cross-validation grouped by problem:
AUROC among unverified solutions 0.76, and 0.64 (GSM8K) to 0.83 (Omni-MATH) within each source, so the
model does not merely separate easy competitions from hard ones; calibration error 0.05. On the held-out
test split the system's AUROC rose from 0.573 to 0.757 [0.736, 0.778], below the cross-validated 0.80, as
expected from a model chosen on dev.

The signals are plain and readable from the coefficients: long answers are wrong more often (the largest
weight), as are answers without a stated final answer, with emphatic words ("clearly") or with
self-corrections ("wait"), while more written and checked equations go with fewer errors. Reasons shown
to the reviewer use the side of the average a feature is on, so a long answer is never described as
"little or no work", and none are shown when the model leans towards "right". These signals were
learned from competition solutions written by open models; on a tutor's answers they may rank
differently, and they should be checked on the deployment's own labels (Phase 12) before anyone relies on
the order.

A second question was whether a `correct` verdict should be trusted less when few of its steps were
checked. On dev, 3 of 25 `correct` verdicts are wrong (12%, 95% CI 4–30%), and the share of checked
steps (0.00, 0.27 and 0.86 for the three) does not separate them from the 22 right ones. Every value in
that interval would still allow the answer at every student level, so the policy is unchanged; deciding
it needs labelled tutor answers.

## 11. A class report for teachers

A verdict per answer helps a student; a teacher needs the pattern. `POST /v1/report` scores a class's
answers and aggregates them: by teaching topic, by kind of mistake, by student and by assignment, with a
queue of the unverified answers most likely to be wrong. The kinds of mistake are named from the checks
the verifiers already produce (their messages are fixed templates): the wrong side of a boundary, a wrong
endpoint, missing or extra solutions, degrees for radians, a differentiation or integration step, a
missing `+ C`, an arithmetic slip, an invalid step, or a wrong final answer, from the most specific rule to
the most general. Naming never changes a verdict, and the code sits outside the hashed verifier code, so
it can change without invalidating the risk model. On the generated dev sets every error type the
generators model maps to the kind a teacher would expect (a reversed sign to "wrong side of a boundary",
a missing root, a missing quadrant, a missing family or a particular solution to "missing solutions", an
out-of-range angle to "extra solutions", degrees for radians to its own kind). Misconceptions that the
checks only see as a wrong value (a sign error inside a computation, an off-by-one count) are reported as
"wrong final answer": the report never claims more about a mistake than a check established. Student
labels are used only to group the response and are not stored.

## 12. Matrices and proofs of identities

**Matrices.** Matrix literals are found in the raw text before normalization, because normalization would
turn `[[1, 2], [3, 4]]` into nested lists and `\begin{pmatrix}` into nothing; each literal becomes a
placeholder, and the rest of the text is normalized as usual. A small recursive-descent evaluator (no
`eval`, at most 6×6, exact rationals) computes expressions in named matrices and placeholders: sums,
products, scalar multiples, integer powers, `^T`, `^(-1)`, a scaled identity `I`, `det`, `tr`, `rank` and
`adj`. A product whose sizes do not match and the inverse of a singular matrix are not errors of the
evaluator but answers: "AB is not defined" and "A has no inverse" are claims that can be right. When a
claim is wrong, it is compared with what each known misconception would have produced from the same
operands (an entry-by-entry product, BA for AB, ad + bc, uniform cofactor signs, the adjugate without the
division, a swap without the negation, reciprocals of entries, an unchanged transpose, the diagonal as the
eigenvalues), and a match is named in the feedback and in the class report ("Matrix rule misapplied").
Steps that state a matrix or a determinant are evaluated; ordinary arithmetic in the same answer goes to
the generic check. Eigenvalues are verified only when they are real and rational, as a multiset.

**Proofs of identities.** "Prove that L = R" has no final value to compare. The verifier therefore checks
the proof's structure: every link `a = b` of the written chain must be an identity over the reals (checked
with the same equivalence test as expression steps), and the links that hold must connect a form of L to a
form of R. Nodes are keyed by the *unevaluated* parse (`parse_structure`), because SymPy's automatic
simplification would otherwise merge `(x + 1)^2 − (x − 1)^2` with its expansion and make every proof look
connected; the restatement of the question ("LHS = RHS") is excluded from the graph. A link that fails is
reported with a counterexample at small values (and at standard angles when trigonometric functions are
present), and if replacing one subterm by a known slip reproduces the wrong side, the slip is named: a
power or a square root split over a sum, sin 2u as 2 sin u, cos 2u as 2 cos u, the reciprocal of a sum.
Concluding that a true identity is false is an incorrect answer; for a false statement only "not an
identity" is right. Statements with conditions, inequalities or more than three variables are not claimed.

**Evaluation.** Two generated sets (`data/matrices/`, 610 dev and 913 test answers; `data/identities/`,
360 dev and 540 test answers) were used as before: dev until perfect, test once. Every test answer in both sets is decided and classified correctly: no
correct answer is blocked and every wrong one is. Dev surfaced four verifier bugs and three generator bugs, listed in the datasheet; a fourth generator
bug (too few distinct polynomial identities, so the first test split had none) was found in the first
test run's family table, and that run was discarded and the set regenerated before release. No
verdict changed on any earlier dev split or on ProcessBench dev, where no problem is claimed by either
verifier: competition matrices and proofs are rarely in these forms. On ProcessBench test one more
solution is decided, as wrong, which its label confirms (168 of 1,598 wrong solutions blocked, 167 in
v1.6.0); the other frozen test splits are identical. These are specification tests, not
accuracy estimates.

## 13. Streaming verification

Tutor models stream their answers, and the cheapest moment to catch a wrong step is before the answer is
finished: the generation can be stopped and redone before the student has read anything. Streaming
verification checks each step as soon as it is complete. A step is complete when a line break, a sentence
end followed by whitespace (so a decimal point that is still being written does not end it), an arrow or a
semicolon follows it, and no bracket, `$` or LaTeX environment is open (a matrix written over several lines
is checked only once it is closed). On that prefix only the step checks run: the last step written so far
is not the final answer, and a step that keeps one root of two is only an error if the final answer also
misses the other, so lost roots wait for the end. The finished answer is scored by the unchanged pipeline,
so no verdict can change.

The difficulty is that a line can be withdrawn after it is written. "x = 8. That's not right, ..." and,
on real solutions, substitutions such as "2 + √(3 − 2) = 3 − 2, 2 + 1 = 1 (False)", where the false
equation is written down in order to reject the candidate. An alert is therefore *provisional* until a later
step is complete, and in a paragraph that substitutes or checks values until that paragraph has closed. On
ProcessBench dev, provisional alerts raised one false alarm on a correct solution (exactly that
substitution); confirmed alerts raised none, and every confirmed alert agreed with the finished verdict.
The price is that an error in the second-to-last step is confirmed only when the answer ends.

| Held-out split | Wrong answers caught at the end | Caught early | Share written at the alert (median) | Correct answers with an alert |
|---|---|---|---|---|
| HG-Bench test | 100.0% | 45.3% | 69.6% | 0.0% |
| HG-Bench test-OOD | 100.0% | 39.5% | 59.8% | 0.0% |
| ProcessBench test | 10.5% | 8.6% | 78.7% | 2.4% |
| Generated sets (inequalities to identities) | 98.4–100% | 17.0–68.9% | 61.8–71.4% | 0.0% |

On ProcessBench test, about four in five of the wrong solutions the system catches at all are caught
before the solution is finished. The 2.4% of correct solutions with a confirmed alert (20 of 841) are all
solutions that the finished verdict blocks as well (it blocks 3.0%): streaming adds no false alarm of its
own, it raises the existing ones earlier; on ProcessBench dev there were none. Every confirmed alert on
every held-out split agreed with the finished verdict. Errors that live only in the final statement can be
caught only at the end, which is why early catches are lower than final ones on the generated sets.
Full table: [results.md](results.md#streaming-verification).

`POST /v1/score/partial` is stateless (a client sends the text so far, for example at every line break),
and the `/v1/stream` WebSocket keeps the text on the server and sends a progress message only when a chunk
completes a step. Each check runs in the same time-boxed worker pool as a full analysis.

## 14. Limitations and next steps

- **Coverage of real solutions.** On ProcessBench the verifiers decide 10.6% of solutions. Most of the
  rest is counting with conditions, geometry and case analysis, which need a formalization step
  (an LLM that translates, never judges) rather than more patterns.
- **A right number after a wrong step.** For value problems a `correct` verdict means the final number is
  exact and no step was found wrong, not that every step was checked. On dev no feature separates the
  three such cases from the right answers (§10); this needs labelled tutor answers.
- **Synthetic evaluation.** The benchmark's error model was written by the same developers as the
  verifiers. Production tutor errors include misreadings, unit mistakes and word-problem reasoning,
  none of which HG-Bench contains. The most valuable next step is a teacher-labelled sample of real
  tutor outputs. v1.9.0 provides the whole pipeline for it ([teacher_study.md](teacher_study.md)): import
  or generation of answers, blind batches with two teachers per answer, a labelling tab, agreement
  (Krippendorff's alpha, Cohen's kappa), adjudication, and a held-out split the existing evaluators score.
  What it cannot provide is the teachers: no labels have been collected, so this limitation stands. Two AI models
  labelled 100 generated tutor answers as a stand-in; on the 74 held out, 6 of 18 wrong answers are blocked and 0 of 56
  correct ones. Labels from models of the same family as the tutor do not remove the limitation.
- **Scope.** Word problems need semantic parsing of the question. Since v1.10.0 an LLM can translate the question into
  a program that the system runs, so the LLM is never trusted to *judge* correctness itself (optional, off by default).
  On 278 held-out GSM8K answers it raises wrong answers blocked from 2.7% to 78.2%, but 5 of 131 correct
  answers are blocked and 6 wrong ones approved: agreement between translations does not rule out a shared
  misreading, nor a wrong step before a right final number. Counting with conditions, trigonometric equations
  without a closed-form solution and integer conditions with further constraints ("x is even") are not
  modelled. Proofs other than a chain of equalities (induction, cases, inequalities) and matrices with
  symbolic or complex entries are not modelled either.
- **Comparison with an LLM judge.** On held-out ProcessBench (2,439 solutions, scored once), Claude Haiku 5.5 as a
  judge, with a threshold chosen on dev, blocks 89.0% of wrong and 2.3% of correct solutions, against 10.5% and 3.0%
  for the verifiers. A hybrid that trusts the verifiers first blocks 89.5% and 5.0%: no better than the judge alone.
  The benchmark is public, so contamination cannot be excluded there; on 1,200 answers from our generated sets, written
  after the model was trained, the same judge and threshold block 93.0% of wrong and 2.0% of correct answers. Those
  errors are injected, so natural tutor errors on unseen problems remain to be measured.
- **Extraction.** Locating the final claim is heuristic. Failures are conservative (`unverified`,
  never `correct`) but cost recall.

## References

- Cobbe et al. (2021). *Training Verifiers to Solve Math Word Problems* (GSM8K).
- Gebru et al. (2021). *Datasheets for Datasets*.
- Guo et al. (2017). *On Calibration of Modern Neural Networks*.
- Hendrycks et al. (2021). *Measuring Mathematical Problem Solving with the MATH Dataset*.
- Zheng et al. (2024). *ProcessBench: Identifying Process Errors in Mathematical Reasoning*.
- Lightman et al. (2023). *Let's Verify Step by Step*.
- Meurer et al. (2017). *SymPy: symbolic computing in Python*.
- Mitchell et al. (2019). *Model Cards for Model Reporting*.
- Zadrozny & Elkan (2002). *Transforming Classifier Scores into Accurate Multiclass Probability Estimates*.
