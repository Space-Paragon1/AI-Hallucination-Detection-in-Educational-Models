# Hallucination Guard

**Catches wrong answers from AI math tutors before a student sees them, and says which step is wrong.**

**Try it: [hallucination-guard.vercel.app](https://hallucination-guard.vercel.app)**

Hallucination Guard sits between a tutoring model and the student. Given the question and the tutor's
answer, it parses the problem, re-solves it with SymPy, checks the final answer *and every
intermediate step*, and returns:

- a **verdict**: `correct`, `incorrect`, `flawed_reasoning` or `unverified`
- the **verified answer** when the tutor's answer is wrong
- the **failing step**, with what was expected and what was claimed
- a **calibrated risk** (P(hallucinated)), turned into an action (`allow`, `review`, `block`) with
  stricter thresholds for younger students

![Result view: an invalid derivative step is caught even though the final answer is right](docs/assets/ui-result.png)

For teachers, a **class report** turns a class's tutor answers into what to act on: which topics the
tutor gets wrong, which kinds of mistake it makes (missing solutions, a sign not reversed, a wrong
endpoint, an invalid step…), per student and per assignment, and the unverified answers to review first.

![Class report: kinds of mistake and mistakes by topic across a class](docs/assets/ui-class-report.png)

## Results

Evaluated on **HG-Bench**, a benchmark built for this project with problem-disjoint splits and an
out-of-distribution split, plus a small set of hand-written tutor answers.
Full tables, confidence intervals, ablations and failure analysis are in **[docs/results.md](docs/results.md)**.

| | v0.2 (previous) | **v1** |
|---|---|---|
| Test: AUROC | 0.50 | **1.000** |
| Test: hallucinations blocked / correct answers blocked | 39.6% / 39.7% | **99.8% / 0.0%** |
| Test-OOD (unseen problem types + style): AUROC | 0.48 | **0.999** |
| Test-OOD: blocked / falsely blocked | 18.4% / 18.2% | **99.9% / 0.0%** |
| Challenge (hand-written): AUROC | 0.65 | **0.986** |
| Challenge: blocked / falsely blocked | 69.7% / 53.8% | **81.8% / 0.0%** |
| Calibration error (ECE, Test-OOD) | 0.228 | **0.009** |
| Latency, end to end (p50 / p95) | n/a | **9 ms / 21 ms** |

Read these with three caveats, all spelled out in the results doc:

- **v0.2 had reported AUROC 1.000.** Its dev split shared 93 of 96 questions with its training
  data. On unseen problems it performs at chance.
- **HG-Bench is synthetic**, and its families are the ones the verifiers support. Perfect in-scope
  numbers show the verifiers handle these problem types across notations. They do not show every tutor
  answer is covered.
- **Out-of-scope problems** (geometry, most counting, and word problems unless translation is switched on) come back `unverified`. They are
  sent to review (risk 0.50-0.59) and never auto-approved or blocked, but they are not detected either.
  That is why Challenge recall was 82%, not 100%, in the frozen v1.0.0 run.

### Real LLM solutions (ProcessBench)

HG-Bench covers the problem types the verifiers were built for. To see what happens on real model output,
the guard is also scored on [ProcessBench](https://huggingface.co/datasets/Qwen/ProcessBench): 3,400
solutions written by real LLMs to GSM8K, MATH, OlympiadBench and Omni-MATH problems, with expert labels for
the first wrong step. Changes are made on a 30% dev split. The 70% test split (2,439 solutions) is scored
once per release and frozen.

| ProcessBench test (held-out) | v1.0.0 | v1.1.0 | v1.2.0 | v1.3.0 | v1.4.0 | v1.5.0 | v1.6.0 | v1.7.0 | v1.8.0 | v1.9.0 | v1.9.1 | v1.10.0 | v1.10.1 | **v1.11.0** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Error verdicts that are right | 64.3% | 88.2% | 87.9% | 87.2% | 87.2% | 87.0% | 87.0% | 87.0% | 87.0% | 87.0% | 87.0% | 87.0% | 87.0% | **87.1%** |
| Correct solutions blocked | 54.0% | 2.3% | 2.4% | 2.6% | 2.6% | 3.0% | 3.0% | 3.0% | 3.0% | 3.0% | 3.0% | 3.0% | 3.0% | **3.0%** |
| Wrong solutions approved as `correct` | 4 | 0 | 0 | 1² | 1² | 3² | 3² | 3² | 3² | 3² | 3² | 3² | 3² | **3²** |
| Wrong solutions blocked | 65.2%¹ | 8.9% | 9.1% | 9.4% | 9.4% | 10.5% | 10.5% | 10.5% | 10.5% | 10.5% | 10.5% | 10.5% | 10.5% | **10.6%** |
| Solutions the verifiers could decide | 17.4% | 7.8% | 8.1% | 9.4% | 9.4% | 10.5% | 10.5% | 10.5% | 10.5% | 10.5% | 10.5% | 10.5% | 10.5% | **10.6%** |
| Risk score ranks wrong above right (AUROC) | 0.558 | 0.562 | 0.564 | 0.573 | 0.757 | 0.757 | 0.757 | 0.757 | 0.757 | 0.757 | 0.757 | 0.757 | 0.757 | **0.759** |

¹ v1.0.0 blocked most solutions it could not check, right or wrong alike.
² Of 57 (v1.3.0, v1.4.0) and 63 (v1.5.0 to v1.10.1) and 65 (v1.11.0) solutions labelled `correct`. ProcessBench counts a solution as
wrong if any step is wrong, even when the final answer is right. Each release that checks the final answer
of more problems also approves more of these; on dev the pattern appears as a step that drops a root
(`y = √36 = 6`, losing `y = −6`) before a right final answer. Test solutions are not inspected, so this cause
is the likely one, not a confirmed one. v1.5.0 also blocks 3 more of the 841 correct solutions (25 in all). v1.6.0 (the class report) gives the
same aggregate on every frozen test split. v1.7.0 (matrices and proofs) decides one more ProcessBench test
solution, correctly as wrong (168 of 1,598 wrong solutions blocked, 167 before); the rounded figures do not
change, and the other frozen test splits are identical. v1.8.0 (streaming) and v1.9.0 (teacher labelling) change no
verdict: every frozen test aggregate is identical to v1.7.0. v1.9.1 fixes logarithms whose base is typed without an
underscore (`log3(81)` was read as 81 ln 3, so a correct answer was judged wrong); none of the frozen sets
writes logarithms that way, so their aggregates are again identical. v1.10.0 adds the word-problem translation below;
it is off by default and off in this table, so nothing here changes. v1.10.1 reads a plain `log` in either of its two
meanings (base 10 at school, natural in calculus): `log(100) = 2` used to be judged wrong. No frozen aggregate changes. v1.11.0 (school questions) decides three more ProcessBench test
solutions, all rightly: two more correct ones approved and one more wrong one blocked.

Most errors in competition math are in reasoning the verifiers cannot check (counting arguments, geometry,
proofs). Those solutions come back `unverified` and go to a person. When the guard does name an error, it
is right 87% of the time. Since v1.4.0 the review queue is ordered: a small model trained on real
solutions ranks unverified answers by how likely they are to be wrong (long answers, no stated final
answer, emphatic or self-correcting language), without changing any verdict or action. See [docs/results.md](docs/results.md#real-llm-solutions-processbench-held-out).

### Inequalities

v1.2.0 verifies one-variable inequalities (linear, compound, absolute value, quadratic, rational) against
their exact solution set. On a separate generated set whose errors model known misconceptions (not
reversing the sign after dividing by a negative, a wrong endpoint, solving only one case of `|x − a| > b`,
"and" for "or"), the held-out split of 960 answers is decided and classified correctly in every case. The
generator and the verifier were written together, so this shows the verifier meets its specification; it
is not an estimate of accuracy on real tutor output. See [docs/results.md](docs/results.md#inequalities).

### Value problems

v1.3.0 verifies questions whose answer is one number derived from what they state: gcd and lcm,
remainders and last digits, divisor counts, the sum or largest of an equation's solutions, "if 3x + 7 = 22,
what is 2x − 1?", f(g(2)), the minimum of a quadratic, and plain counting (the letters of BANANA, a
committee of 3 from 10, 8 people around a table with rotations equivalent). A question is claimed only when
every word belongs to the pattern, so "the sum of the *positive* solutions" or a seating with "adjacent"
stays unverified. On a generated set of eight families (1,920 held-out answers), every answer is decided,
no correct answer is blocked and 98.4% of wrong ones are; the misses are wrong steps inside "Substitute:"
lines, which the arithmetic check skips on purpose. On ProcessBench dev, coverage rose from 8.8% to 11.0%
with no new false alarm. See [docs/results.md](docs/results.md#value-problems).

v1.11.0 adds everyday school questions: sums and counts over a range, arithmetic and geometric sequences, number
bases, a trigonometric value from a quadrant, and k-letter words. It also checks form: a factored answer must be fully
factored and a rationalized one must have no root below. On a generated set (1,676 held-out answers, seven families) every
answer is judged rightly; that shows the verifier meets its specification, not how accurate it is on real answers. See
[docs/results.md](docs/results.md#school-questions).

### Trigonometric equations, systems and integer conditions

v1.5.0 verifies trigonometric equations (sin, cos, tan; linear, double angle, quadratic in one function)
on an interval or in general, in radians or degrees. Solutions are compared as periodic sets, so
`π/6 + 2kπ or 5π/6 + 2kπ`, `(-1)^k π/6 + kπ` and a list of angles on [0, 2π) are all read, and the
feedback names a missing family, a period that is too short, a solution outside the interval or degrees
written for a radian question. It also verifies systems of inequalities ("x + 1 > 3 and 2x − 5 ≤ 7") and
integer conditions ("the smallest integer x such that …", "how many integers …", "their sum"). On two new
generated sets (720 and 954 held-out answers) every answer is decided and no correct answer is blocked;
one wrong answer of 474 in the second set is approved. On ProcessBench dev, coverage rose from 11.0% to
11.7% with no new false alarm; on test see the table above. See [docs/results.md](docs/results.md#trigonometric-equations).

### Matrices and proofs of identities

v1.7.0 verifies matrix questions: products and other expressions in named matrices (AB, 2A − B, A^T B,
A^(-1)), and the determinant, inverse, transpose, trace, rank or eigenvalues of a matrix, written as
`[[1, 2], [3, 4]]`, `[1 2; 3 4]` or a LaTeX `pmatrix`. "AB is not defined" and "A has no inverse" can be
right answers. A wrong answer is matched against known misconceptions, so the feedback says *this
multiplies entry by entry*, *this is BA, not AB* or *the determinant is ad − bc, not ad + bc*. It also
checks proofs of identities ("prove that (x + 3)² − (x − 3)² = 12x"): every step of the chain must be an
identity, and the steps must join the two sides. A step that fails gets a counterexample, and slips such
as squaring a sum term by term or writing sin 2x as 2 sin x are named. On two
new generated sets (913 and 540 held-out answers) every answer is decided and classified correctly. No verdict
changed on any earlier dev set; on ProcessBench test one more wrong solution is caught. See [docs/results.md](docs/results.md#matrices).

### Streaming: catching a wrong step before the answer is finished

v1.8.0 checks a tutor answer while it is being written. Each step is checked as soon as it is complete,
and a wrong step that the next step does not withdraw returns `recommendation: "stop"`, so the generation
can be stopped and redone before the student sees anything ([API](#streaming)). On held-out answers it stops 45% of the wrong HG-Bench answers and 137 of the 167 ProcessBench test errors it catches at all before they are finished, typically with 60–80% of the answer written; every confirmed alert agreed with the finished verdict, and it raised no alert on a correct answer that the finished check would have passed. See
[docs/results.md](docs/results.md#streaming-verification).

![Live check: the tutor is stopped at a wrong step, before it writes its final answer](docs/assets/ui-live-check.png)

### Word problems: a language model translates, the system solves

Set `HG_FORMALIZER_MODEL=claude-haiku-5-5` and a key (`ANTHROPIC_API_KEY`) to switch it on; it is off by default. The
model turns the *question* into a small program. It never sees the answer and never judges it. The system runs the
program itself, and uses it only if it invents no number and three independent translations agree
([how it works](docs/architecture.md#word-problems-optional)). On 278 held-out GSM8K answers from ProcessBench:

| | Verifiers alone | With translation |
|---|---|---|
| Answers decided | 1.4% | **87.4%** |
| Wrong answers blocked (of 147) | 2.7% | **78.2%** |
| Correct answers blocked (of 131) | 0.0% | **3.8%** (5) |
| Wrong answers approved as `correct` | 0 | **6** |

Unlike the other verdicts these are not proofs: every translation can misread a question the same way. GSM8K is public,
so new problems may be harder. The model cost about $0.0002 per question (three translations, batch price).

### A language model as the judge, compared

Claude Haiku 5.5 reading each solution and naming the first wrong step, on the same 2,439 held-out ProcessBench
solutions (scored once). This is an experiment (`python -m experiments.judge`), not part of the app:

| | Wrong blocked | Correct blocked |
|---|---|---|
| Verifiers alone | 10.5% | 3.0% |
| Judge alone, strict threshold | **89.0%** | **2.3%** |
| Hybrid (verifiers first, then judge), strict threshold | 89.5% | 5.0% |

**The judge alone beats the hybrid**: the verifiers add almost no caught errors here and roughly double the correct
solutions blocked. ProcessBench has been public since December 2024, so the model may have seen it. On 1,200 held-out
answers from this project's generated sets, written after the model was trained, the same judge and threshold block
93.0% of wrong and 2.0% of correct answers, so memorized answers do not seem to explain its score. Those mistakes are
injected by a generator, though, not made by a real tutor. The judge also needs a paid request per answer (about $0.0002 at batch prices) and explains
nothing by calculation. [All variants and intervals](docs/results.md#a-language-model-as-the-judge-and-a-hybrid).

### Teacher-labelled real answers: ready for labels, none collected yet; an AI-labelled stand-in

Every figure above comes from generated answers or from competition solutions labelled by researchers.
v1.9.0 adds what is needed to measure the system on the answers that matter, those of the tutor model
actually deployed, judged by teachers: import from tutor logs (or generation with a free local model),
blind per-teacher batches, a **Label** tab, inter-annotator agreement (Krippendorff's alpha, Cohen's
kappa), adjudication, and a held-out split that the existing evaluators score. No teacher labels exist
yet, so no result from this set is reported. Protocol and guide for teachers:
[docs/teacher_study.md](docs/teacher_study.md).

As a stand-in, two AI models (Claude Opus 5.6 and Sonnet 5.6) labelled 100 tutor answers written by Claude Haiku 5.5. **No
person has checked these labels.** On the 74 held-out answers v1.11.0 blocks 6 of 18 wrong ones (33%, 95% interval 13 to
58%) and none of 56 correct ones; all 17 answers it approves are right, and 51 are left for a person. v1.10.0
gave the same figures: none of these 74 questions is of a type added in v1.11.0.
[Method and limits](docs/teacher_study.md#ai-labelled-round-december-2026).

![Label screen: a teacher judges an answer and selects its first wrong step; the system's verdict is never shown](docs/assets/ui-label.png)

## Quick start

Requires Python ≥ 3.10 and Node ≥ 20.

```bash
make setup PYTHON=python3.12   # .venv + Python and npm dependencies
make api                       # API on http://localhost:8000 (interactive docs at /docs)
make web                       # UI on http://localhost:5173
```

Or with Docker: `docker compose up --build` (or `make up`) gives the UI on http://localhost:8080 and the API
on :8000. Teacher feedback is kept in the `feedback` volume. On macOS without Docker Desktop,
`brew install colima docker docker-compose && colima start` works.

`make help` lists every task: `lint`, `test`, `reproduce`, `retrain`, and more.

### Hosting it

`vercel.json` runs the UI and the API container as one site on Vercel. Import the repository there and set
these variables; every push to `master` then deploys.

| Variable | Value | Why |
|---|---|---|
| `PORT` | `8000` | The port the container listens on |
| `HG_FEEDBACK` | `off` | There is no lasting disk, so answers to "is the tutor correct?" would be lost; the UI stops asking |
| `HG_MAX_BATCH_ITEMS`, `HG_MAX_REPORT_ITEMS` | `50`, `100` | Keeps the slowest request within the host's time limit |

Add a rate limit too, as the API has none of its own. The public site allows each IP address 200 requests per 60
seconds on paths starting with `/v1/`, set as a rule in the project's Vercel Firewall.

The API writes questions and answers nowhere when feedback is off. "Copy link to this check" puts them in the
address, so a host's request log can hold the ones people share that way.

## API

```bash
curl -s localhost:8000/v1/score -H 'Content-Type: application/json' -d '{
  "question": "Solve for x: 2x + 5 = 17",
  "model_answer": "Subtract 5 from both sides: 2x = 12. Divide by 2: x = 5.",
  "student_level": "Algebra I"
}'
```

```jsonc
{
  "risk": 0.99, "label": "high_risk", "action": "block_and_verify", "verdict": "incorrect",
  "correction": "x = 6", "claimed": "x = 5",
  "guidance": "Do not show this answer. The verified answer is x = 6 (the response claims x = 5).",
  "steps": [
    {"index": 0, "text": "Subtract 5 from both sides: 2x = 12.", "status": "pass"},
    {"index": 1, "text": "Divide by 2: x = 5.", "status": "fail"}
  ],
  "checks": [
    {"name": "final_answer", "status": "fail", "expected": "x = 6", "observed": "x = 5",
     "message": "x = 5 does not satisfy the equation: the left side becomes 15 but the right side is 17. ..."},
    {"name": "step", "status": "fail", "step": 1,
     "message": "Invalid step: 2x = 12 does not imply x = 5 (solution changes from x = 6 to x = 5)."}
  ],
  "thresholds": {"medium": 0.35, "high": 0.65},
  "model": {"source": "model+evidence", "model_risk": 0.99, "evidence_bounds": [0.9, 1.0], "version": "1.11.0+…"},
  "contributions": {"…": 0.0}, "features": {"…": 0.0}, "latency_ms": 9.1, "request_id": "…"
}
```

| Endpoint | Purpose |
|---|---|
| `POST /v1/score` | Score one answer |
| `POST /v1/score/batch` | Score up to 100 answers in parallel |
| `POST /v1/score/partial` | Check an answer **while it is being written**: send the text so far; complete steps are checked and a confirmed wrong step returns `recommendation: "stop"`. With `done: true` it returns the full score |
| `WS /v1/stream` | The same as a WebSocket: send `start`, then `chunk`s as tokens arrive, then `end`; a `progress` message comes whenever a step is completed, then one `final` |
| `POST /v1/report` | Class report: score up to 500 answers (with optional `student` and `group`) and aggregate them by topic, kind of mistake, student and group, with a review queue. Nothing is stored |
| `POST /v1/feedback` | Record a teacher's correctness label (used by `make retrain`) |
| `GET /v1/meta` | Student levels, thresholds, limits, kinds of mistake, model metadata |
| `GET /health` | Liveness and model status |

Every score response also lists `categories`: the kinds of mistake its checks found, most specific
first (`sign_reversal`, `endpoint`, `missing_solution`, `extra_solution`, `units`, `calculus_rule`,
`matrix_rule`, `algebra_rule`, `missing_constant`, `arithmetic`, `invalid_step`, `wrong_answer`). They name what the verifiers found and
never change a verdict.

### Streaming

A tutor model streams its answer, so a wrong step can be caught before the answer is finished, and the
generation stopped and redone before the student sees anything:

```python
import httpx

URL = "http://localhost:8000/v1/score/partial"
text = ""
for token in tutor_model.stream(prompt):              # your model's token stream
    text += token
    if "\n" in token or ". " in token:                 # a step may have ended
        r = httpx.post(URL, json={"question": question, "partial_answer": text}).json()
        if r["recommendation"] == "stop":              # a confirmed wrong step
            break                                      # stop and regenerate
score = httpx.post(URL, json={"question": question, "partial_answer": text, "done": True}).json()["score"]
```

The `/v1/stream` WebSocket does the same with one connection: the server sends a `progress` message
(the same body) whenever a chunk completes a step, and a `final` message after `end`.

A step is checked once it is complete (a line break, sentence end, arrow or semicolon follows it and no
bracket or `$` is open). An alert is *provisional* until a later step is complete, because the next
sentence can still withdraw a line; in a paragraph that substitutes or checks values it waits until the
paragraph ends. The "Live check" tab of the UI replays an answer this way.

The v0.2 routes `POST /score` and `POST /feedback` still work and return a superset of the old response.

## What is verified

| Problem type | Examples of what's caught |
|---|---|
| Linear and quadratic equations, any variable | wrong value, **missing or extra roots**, invalid step (`2x = 12 → x = 8`) |
| 2×2 linear systems | wrong pair, back-substitution errors, inconsistent steps |
| Arithmetic and order of operations | wrong result, false intermediate claims (`18 ÷ 3 = 5`) |
| Expanding and simplifying | non-equivalent result or rewrite |
| Derivatives (incl. higher order, `d/dx[...]` steps) | wrong rule, dropped chain factor, invalid term-by-term steps |
| Indefinite integrals | wrong antiderivative (checked by differentiation), missing `+ C` (warning) |
| Definite integrals | wrong value, swapped bounds |
| Limits (finite, ±∞, one-sided) | wrong value, false "does not exist", 0/0 misread |
| Inequalities in one variable: linear, compound (`-3 < 2x + 1 ≤ 7`), `\|x − a\|`, quadratic, rational | sign not reversed after dividing by a negative, endpoint wrongly included, one case of an absolute value, "and" for "or", the inside for the outside, an invalid step with a right answer |
| Value problems: gcd, lcm, remainders, digits, divisors; sum / product / largest / number of solutions; an expression given equations; function values; minimum and maximum; plain counting | wrong number; a root that is not one (`x = 4` when the roots are 2 and 3) anywhere in the work; a wrong completed square; lcm for gcd, `n!` without dividing for repeated letters, a circle counted as a row |
| School questions: sums and counts of multiples, odd or even integers in a range; arithmetic and geometric sequences; number bases; a trig value from a quadrant; k-letter words; factoring and rationalizing | one term too many or too few, `a + nd` for the nth term, remainders read backwards, the quadrant's sign ignored, 2 tan A for tan 2A, repeated letters counted as different, an answer not fully factored or with a root still below |
| Trigonometric equations (sin, cos, tan; linear, double angle, quadratic in one function) on an interval or in general, radians or degrees | a solution in the wrong quadrant or missing, a period too short (`kπ` for `2kπ`) or too long, a solution outside the interval, degrees for radians, one period given as the general solution |
| Systems of inequalities; integer conditions (smallest / largest integer, how many integers, their sum) | one inequality only, the union for the intersection, the boundary of a strict inequality as the answer, excluded endpoints counted, `b − a` for `b − a + 1` |
| Matrices: products and expressions (AB, 2A − B, A^T B, A^(-1)); determinant, inverse, transpose, trace, rank, eigenvalues | an entry-by-entry product, BA for AB, a product of mismatched sizes, ad + bc, cofactor signs, the adjugate not divided by the determinant, an inverse of a singular matrix, the diagonal as eigenvalues |
| Proofs of identities ("prove / show / verify that L = R"), algebraic and trigonometric | a step that is not an identity (with a counterexample), a power of a sum taken term by term, sin 2x as 2 sin x, a chain that never reaches the other side, a true identity called false |
| Numeric claims in **any** solution, including problems it cannot solve | `12 × 7 = 74` in a word problem, `C(10, 3) = 130`, `5! = 100` |

Answers can be plain text, Markdown or LaTeX (`\frac`, `\boxed`, `\int_0^1`, `\lim_{x \to 3}`, `\binom`,
`n!`, `\lfloor`, `\le`, `\cup`), with Unicode math (`x²`, `−`, `÷`, `√`, `≤`, `∞`). Inequality answers can be
relations, unions with "or", interval notation (`(-∞, 2] ∪ [3, ∞)`), "no solution" or "all real numbers
except 3". Steps can be on separate lines, joined with arrows,
numbered, or written as prose.

A problem is only claimed when every condition in it is modelled: "find the sum of the positive solutions"
is not reduced to "solve", so the guard never checks an answer against the wrong question. Numeric claims
that the writer does not assert (lines marked false, tested hypotheses, substitution checks) and modular
arithmetic are skipped.

## How it works

```
question + answer
  → normalize (Unicode, LaTeX, Markdown)          backend/app/symbolic/normalize.py
  → parse the problem: kind, unknowns, ground truth backend/app/symbolic/problem.py
  → extract final claim and step chains           backend/app/symbolic/extract.py
  → verify final answer (solution sets, ±C, DNE)  backend/app/verifiers/final_answer.py
  → verify every step (solution-set tracking)     backend/app/verifiers/steps.py
  → verdict + features                            backend/app/core/analysis.py
  → calibrated risk, clipped to evidence bounds   backend/app/core/scoring.py
  → action for the student level                  backend/app/policy/decision.py
```

- **Proofs bound the model.** When SymPy shows the answer is wrong, risk is at least 0.90 whatever the
  model says. When everything verifies, risk is at most 0.25. When nothing can be verified, risk is
  at least 0.50, so the answer always reaches review. The learned model (logistic regression with
  isotonic calibration, stored as JSON) decides only within those bounds.
- **Risk is a property of the answer.** Student level changes only the thresholds: the same answer is
  blocked for a Pre-Algebra student at risk 0.60 and for a Calculus student at 0.75.
- **Safe on untrusted input.** The parser accepts only whitelisted characters, identifiers and
  functions, with limits on size, exponents and expression nodes. It never evaluates code. Verification
  runs in worker processes with a hard timeout, and a pathological input degrades to `unverified`.

More detail: [architecture](docs/architecture.md) · [benchmark datasheet](docs/dataset.md) ·
[model card](docs/model_card.md) · [technical report](docs/technical_report.md) ·
[reproducing results](docs/experiments.md) · [roadmap and v0.2 audit](ROADMAP.md)

## Reproducing the results

```bash
make reproduce   # benchmark → verification → v0.2 baseline → train → evaluate → docs/results.md
make eval-real   # download ProcessBench (pinned, hash-checked) and score the dev split
make eval-ineq   # regenerate the inequality set and score its dev split
make eval-values # regenerate the value-problem set and score its dev split
make eval-trig   # regenerate the trigonometric-equation set and score its dev split
make eval-cond   # regenerate the systems / integer-conditions set and score its dev split
make eval-matrix # regenerate the matrix set and score its dev split
make eval-identity # regenerate the proofs-of-identities set and score its dev split
make eval-school # regenerate the school-question set and score its dev split
make eval-teacher  # build the teacher-labelled splits from data/teacher/labels and score dev
```

Every step is deterministic: seeded generation, and caches keyed by a hash of the verifier code. The
v0.2 baseline is rebuilt from its git commit and run in a separate process. See
[docs/experiments.md](docs/experiments.md).

## Repository layout

```
backend/app/        FastAPI service: symbolic core, verifiers, scoring, policy, routers
backend/models/     risk_model.json (portable model, versioned)
data/benchmark/     HG-Bench splits + manifest (hashes, leakage audit)
data/challenge/     72 hand-written tutor answers
data/legacy/        v0.2 datasets and generators, kept for the baseline
data/inequalities/  inequality evaluation set (generated; dev and test)
data/values/        value-problem evaluation set (generated; dev and test)
data/trig/          trigonometric-equation evaluation set (generated; dev and test)
data/conditions/    systems and integer-conditions evaluation set (generated; dev and test)
data/matrices/      matrix evaluation set (generated; dev and test)
data/identities/    proofs-of-identities evaluation set (generated; dev and test)
data/school/        school-question evaluation set (generated; dev and test)
data/external/      ProcessBench, downloaded by `make processbench` (not committed)
data/teacher/       real tutor answers and teachers' labels (local only, not committed)
experiments/        benchmark generator, featurize, train, evaluate, report, retrain_from_feedback
experiments/external/  ProcessBench conversion; held-out evaluation of ProcessBench and the generated sets
experiments/teacher/   teacher labelling: import, batches, agreement, gold splits
frontend/           React + Vite reviewer console (single, live check, batch, class report, label, history)
docs/               results, architecture, datasheet, model card, technical report
tests/              pytest suite (parser security, verifiers, API, runner, benchmark gate)
```

## Limitations

- **Scope**: word problems (unless translation is switched on), counting with conditions (adjacency, reflections, identical objects),
  geometry, matrices with symbolic entries and proofs other than a chain of equalities (induction, cases,
  inequalities) are not verified beyond their arithmetic. Inequalities are verified in one
  variable over the reals (regions in the plane are out of scope); trigonometric equations only when SymPy
  gives their solutions in closed form, and integer conditions only on one inequality or system without
  further conditions ("x is even" stays unverified). On real competition solutions (ProcessBench) the
  verifiers decide about 10% of solutions and catch about 10% of errors; the rest go to review.
- **A right final number is not a right solution**: for value problems the final number is exact, but the
  step checks only test that each relation holds at *some* solution, so a step that silently drops a root
  (`y = √36 = 6`) before a right answer passes. On ProcessBench test this most likely let one wrong solution
  through as `correct` in v1.3.0 and three in v1.5.0.
- **Risk score on real answers**: unverified answers are ranked by a model trained on ProcessBench
  (AUROC 0.76 on its held-out split), i.e. on competition solutions by open LLMs. Its signals (length,
  tone, a stated final answer) may rank tutor answers differently; check the order on your own data
  before relying on it. The score only orders review; it never allows or blocks an unverified answer.
- **Evaluation data**: HG-Bench is generated and ProcessBench is competition math, not tutoring. The
  next step is teacher-labelled answers from the tutor model actually deployed; the tooling for it is in
  place ([docs/teacher_study.md](docs/teacher_study.md)), the labels are not.
- **Extraction heuristics**: an unusually phrased final answer can be missed. This yields `unverified`
  (review), never a false `correct`.
