# Architecture

Hallucination Guard is a verification service between a tutoring model and a student. Symbolic
verification produces evidence and a verdict, a calibrated model turns evidence plus surface signals
into a probability, and a policy turns that probability into an action for a given student level.

```
                    ┌──────────────────────── analysis (worker process, time-boxed) ─────────────────────────┐
 question ─┐        │                                                                                        │
           ├─► normalize ─► parse problem ─► ground truth (SymPy)                                            │
 answer ───┘        │            │                     │                                                     │
                    │            ▼                     ▼                                                     │
                    │     extract claim ───────► final-answer verifier ──┐                                   │
                    │     extract step chains ─► step verifier ─────────┼─► checks ─► verdict ─► features    │
                    │     text signals ─────────────────────────────────┘                                    │
                    └───────────────────────────────────────────────────────────────────────────┬────────────┘
                                                                                                │
                      risk model (JSON logreg + isotonic) ─► clip to evidence bounds ─► risk ───┤
                                                                                                ▼
                                                              policy(student level) ─► action, guidance, reasons
```

## Modules

| Layer | Module | Responsibility |
|---|---|---|
| Symbolic core | `symbolic/normalize.py` | Unicode (`−×÷²√π∞`), LaTeX (`\frac`, `\sqrt`, `\boxed`, `\left`, `\int`, `\lim`, `\frac{d}{dx}`), Markdown (bold versus `**` powers), inequality signs (`\le`, `≤`, `\cup`), LaTeX shorthand (`\frac12`, `\log_2 8`), and number words (`infinity`), mapped to one plain dialect |
| | `symbolic/parser.py` | **Safe** parsing (below); `parse_structure` keeps the unevaluated tree, so two forms of one expression (`(x + 1)^2` and `x^2 + 2x + 1`) stay distinct nodes in a proof |
| | `symbolic/equivalence.py` | expression equivalence (randomized numeric testing at 12 points, symbolic fallback), rounding-aware value comparison, real solution sets (`solveset`), relations between solution sets (equivalent, gained, lost, different), 2×2 systems, display formatting |
| | `symbolic/extract.py` | step segmentation (lines, numbered lists, arrows, sentences), math-span detection inside prose, relation chains (`a = b = c`), final-claim location (`\boxed` > "final answer" > "answer is" > named result > conclusion words > last relation > last informative step) |
| | `symbolic/problem.py` | question → `Problem(kind, unknowns, equations, expr, order, bounds, limit point, goal)` for equations, systems, inequalities, derivatives, integrals, definite integrals, limits, evaluation, simplification, identities to prove and matrix questions; a **scope gate** returns `unknown` when the question has words outside the type's instructions |
| | `symbolic/value.py` | **value problems**: one number derived from the question. Number theory (gcd, lcm, remainders, digits, prime factors, divisors) with an exact integer evaluator (recursive descent, no `eval`; base-b literals, factorials and modular powers, with size limits); goals over the solutions of an equation (sum, product, positive difference, largest, count; abstains on repeated or complex roots unless the goal is unambiguous); expressions given equations or a system; function values and compositions; extreme values (`sympy` maximum/minimum, checked to be attained); plain counting; **integer conditions** (the smallest or largest integer, how many integers, their sum) from the integer points of an inequality's solution set. Tried only when no other kind applies, with its own leftover-word gate |
| | `symbolic/trig.py` | **trigonometric equations**: units (degrees from `°`, the word "degrees" or bounds such as 360; radians otherwise; both at once abstains), the domain (`[0, 2π)`, `0° ≤ x < 360°`, "between a and b"), and solution sets as `Periodic` residues modulo a common period, so families and lists of angles compare as sets (`solveset` image sets, cached and sanity-checked by substitution) |
| | `symbolic/matrix.py` | **matrices**: literals (`[[1, 2], [3, 4]]`, `[1 2; 3 4]`, rows on their own lines, LaTeX `pmatrix`/`bmatrix`/`vmatrix`) found in the raw text and masked as placeholders before normalization; an exact recursive-descent evaluator (no `eval`; at most 6×6) for named matrices, sums, products, scalars, powers, `^T`, `^(-1)`, `I`, `det`, `tr`, `rank`, `adj`, with size mismatches and singular inverses reported as undefined; matrix questions (an expression, or the determinant, inverse, transpose, trace, rank or eigenvalues of one matrix) |
| Verifiers | `verifiers/final_answer.py` | compares the claim with ground truth: full solution sets (missing and extraneous roots), "no solution" and "all reals", ordered pairs, antiderivatives by differentiation (`+ C` warning), limits including ±∞ and DNE (one-sided limits), rounding tolerance for decimals |
| | `verifiers/steps.py` | **equation mode** tracks the solution set through the chain of equations, so `2x = 12 → x = 8` fails, disjunctions (`x = 2 or x = 3`) are grouped, squaring that adds roots is a warning, and recovery after an error is accepted; **expression mode** checks every adjacent pair is equal; arithmetic claims (`18 ÷ 3 = 5`); `d/dx[…]` operators are evaluated, `∫ f dx = F` is checked by differentiation; limits check substitution steps; **generic mode** checks numeric claims in any solution, with guards for prose, hypotheses, lines marked false, rounding and integer division; **value mode** adds that every relation among the unknowns holds at a solution of the question's equations (`x = 4` when the roots are 2 and 3 is wrong wherever it appears) and that rewrites of an optimised expression equal it |
| | `verifiers/inequality.py` | inequalities in one variable: exact solution sets over the reals (`solveset`), claims read as relations, compounds, unions ("or", `∪`), interval notation, "no solution", "all real numbers (except c)"; endpoint-level comparison that names a reversed sign or a wrongly included endpoint; steps must keep the set (a linear inequality) or be a case or half of it (compound, absolute value, quadratic; a half keeps the solution's boundary points); **systems** are solved as the intersection, and a step may state one inequality's solution or several together; for integer conditions a step that keeps the integers is valid |
| | `verifiers/trig.py` | trigonometric claims: lists of angles, families with an integer parameter (`π/6 + 2kπ`, `(-1)^k π/6 + kπ`, `±`), "no solution"; compares with the periodic truth and names the mistake (a missing family, a period too short, a solution outside the interval, degrees for radians); a correct partial list is inconclusive unless an interval or the general solution was asked; steps must state a subset or superset of the truth |
| | `verifiers/matrix.py` | matrix claims (a matrix, a number, a list of eigenvalues, "not defined", "no inverse"), read from the boxed answer, the final sentence or the last relation; a wrong answer is compared with the results of named misconceptions (entry-by-entry product, BA for AB, ad + bc, cofactor signs, the adjugate, swap without negation, reciprocals, a transpose left unchanged, diagonal entries as eigenvalues); steps that state a matrix or a determinant are checked, and arithmetic outside them goes to the generic check |
| | `verifiers/identity.py` | proofs of identities: every link of the chain (`a = b = c`, lines starting with `=`, `LHS`/`RHS` replaced by the question's sides) must be an identity over the reals, with a counterexample at simple values when it is not and the slip named when it matches one (a power or root of a sum, a double angle, a reciprocal of a sum); the final check needs the valid links to join a form of one side to a form of the other, ignoring the restatement of the question; "not an identity" is right only for a false statement |
| | `features/text_features.py` | surface signals (hedges, overconfidence, self-correction, length, numbers not in the question), used by the model when evidence is missing |
| Core | `core/analysis.py` | runs the above, assigns `correct`, `incorrect`, `flawed_reasoning` or `unverified`, builds the feature vector and per-stage timings |
| | `core/runner.py` | time-boxed execution in a warm `spawn` process pool (full analyses, partial checks, or any pure function via `call_many`); on a timeout or crash the workers are killed and the pool is recreated, and the request degrades to `unverified` |
| | `core/streaming.py` | **streaming verification**: the complete prefix of a partial answer (it ends at a step boundary with no bracket, `$` or LaTeX environment open) is step-checked without the final-answer check; failures become alerts, *confirmed* once a later step is complete (in a paragraph that substitutes or checks values, once the paragraph has closed); lost roots wait for the final answer; `done` runs the full `analyze`. Pure, outside the hashed verifier code |
| | `core/risk_model.py` | loads and evaluates the portable JSON model with NumPy (and its optional `review` section); returns probability, per-feature logit contributions and standardized values |
| | `core/scoring.py` | clips the model probability to the verdict's evidence bounds; for `unverified` answers the review model's probability `p`, trained on real solutions, sets the position in the review band (`0.50 + 0.09 p`); fixed priors if no model is available |
| | `policy/decision.py` | per-level thresholds → `allow`, `ask_clarifying_or_verify` or `block_and_verify`; reasons and one-sentence guidance |
| | `core/categories.py` | names the kind of mistake each failing check describes (wrong side of a boundary, wrong endpoint, missing or extra solutions, degrees for radians, a differentiation or integration step, missing `+ C`, a matrix rule, an algebra rule in a proof, arithmetic, invalid step, wrong final answer) and maps problem kinds to teaching topics. Presentation only: it reads checks and never changes a verdict, and it sits outside the hashed verifier code so the model version does not depend on it |
| API | `main.py`, `routers/`, `services/scorer.py` | FastAPI app factory, v1 and legacy routes, request IDs, `Server-Timing`, limits, CORS |
| | `routers/report.py`, `services/report.py` | `POST /v1/report`: scores a class's answers and aggregates them by topic, kind of mistake, student and group, with examples per kind and a review queue of unverified answers by risk. Nothing is stored |
| | `routers/stream.py` | `POST /v1/score/partial` (stateless: the text so far, `continue`/`stop`, and the full score once `done`) and the `/v1/stream` WebSocket (start, chunks, end; a `progress` message whenever a chunk completes a step, then `final`; idle timeout, size and message limits) |

## Key design decisions

**Proofs bound the model.** The model is trained on synthetic data and can be wrong out of
distribution; a SymPy proof cannot. The verdict therefore defines bounds: `incorrect` [0.90, 1],
`flawed_reasoning` [0.60, 1], `correct` [0, 0.25], `unverified` [0.50, 0.59]. The model only decides where
proofs are silent, and every response states the bounds that applied. The `unverified` band lies above
every review threshold (≤ 0.45) and below every block threshold (≥ 0.60), so an answer that could not be
checked always goes to a person: it is never allowed automatically and never blocked on the model's say-so.
(v1.0.0 used [0.50, 1]; on real LLM solutions the model extrapolated to about 0.8 and blocked correct
answers it could not check.)

**Claim only what is modelled.** `parse_problem` accepts a problem type only if every word of the question
belongs to that type's instructions; otherwise the problem is `unknown`. Checking an answer against a
simplified version of the question ("solve" for "find the largest solution") was the main source of false
alarms on real solutions. For `unknown` problems the step verifier still checks purely numeric claims,
skipping sentences that do not assert them (marked false, hypotheses, substitutions, modular arithmetic).

**Risk is level-independent.** v0.2 adjusted both the risk *and* the thresholds by student level, so its
"risk" was not a probability of anything. Now the risk estimates P(hallucinated | answer), and the level
only selects thresholds (Pre-Algebra blocks at 0.60, Calculus at 0.75).

**Solution sets, not plug-in checks.** Comparing solution sets catches what plugging in the claimed value
cannot: a missing root (`x = 2` for `x² − 5x + 6 = 0`), an extraneous root, and a "no solution" claim.
Tracking the set through each step localizes the first invalid step.

**Verifier dropout.** Every training row is duplicated with its verifier evidence masked, so the
model has a defined behaviour when verification fails. Without evidence it falls back to text signals
and lands near 0.5 (review), which is the honest answer.

**Portable model.** Logistic regression plus an isotonic map is a few arrays. The file is JSON,
versioned in git, diffable, safe to load, and independent of the scikit-learn version. Explanations
are exact logit contributions.

## Safety

The text that reaches the parser comes from an untrusted model and, through the API, from anyone.

1. **Character whitelist**: digits, ASCII letters, whitespace, `+-*/^().`. Nothing else reaches
   tokenization.
2. **Identifier whitelist**: letter runs are split into known function names (`sin`, `ln`, `sqrt`, …),
   constants (`pi`, `e`, `oo`) and single-letter symbols. `__import__`, `os` or `lambda` become harmless
   products of single letters.
3. **Restricted evaluation namespace**: `{"__builtins__": {}}` plus SymPy constructors only.
4. **Resource guards on the unevaluated tree**: at most 400 characters, 40-digit literals, exponents
   ≤ 200, 600 nodes. `9^9^9^9` is rejected before SymPy evaluates anything.
5. **Wall-clock limit**: 5 s per request (`HG_VERIFY_TIMEOUT_S`) in a killable worker process.
6. **Request limits**: question ≤ 2,000 characters, answer ≤ 6,000, batch ≤ 100 (`413` otherwise).

`tests/test_parser_security.py` asserts that hostile inputs either raise `MathParseError` or produce
only whitelisted node types, and that no side effect occurs.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `HG_MODEL_PATH` | `backend/models/risk_model.json` | risk model to load (evidence priors are used if missing) |
| `HG_FEEDBACK_PATH` | `backend/data/feedback.jsonl` | where `POST /v1/feedback` appends |
| `HG_CORS_ORIGINS` | localhost:5173, 127.0.0.1:5173, localhost:8080 | comma-separated allowed origins |
| `HG_VERIFY_MODE` | `process` | `process` (time-boxed workers) or `inline` (tests and debugging) |
| `HG_VERIFY_WORKERS` | `2` | worker processes |
| `HG_VERIFY_TIMEOUT_S` | `5` | per-request verification deadline |
| `HG_MAX_QUESTION_CHARS`, `HG_MAX_ANSWER_CHARS`, `HG_MAX_BATCH_ITEMS` | 2000, 6000, 100 | request limits |
| `HG_MAX_REPORT_ITEMS` | 500 | answers per class report |
| `HG_FORMALIZER_MODEL` | empty (off) | model that translates word problems; `claude-*` uses the Claude API, anything else needs a URL |
| `HG_FORMALIZER_API_KEY` | empty | key for it; for Claude, `ANTHROPIC_API_KEY` is used if this is empty |
| `HG_FORMALIZER_URL` | empty | OpenAI-compatible endpoint for a model that is not `claude-*` |
| `HG_FORMALIZER_SAMPLES`, `HG_FORMALIZER_MIN_AGREE` | 3, 3 | translations per question, and how many must agree |
| `HG_FORMALIZER_TIMEOUT_S` | 60 | per request to the model |

### Word problems (optional)

With `HG_FORMALIZER_MODEL` set, a question no verifier understands is sent to that model, which translates it into a
small program (`services/formalizer.py`). Only the question leaves the server, never the student's or the tutor's
answer. `symbolic/word.py` runs the program without `eval`, as exact numbers, in the verification workers. It is used
only if every translation runs, none contains a number the question does not state, and all agree on the value; the
answer's final value is then checked like any other value problem. Otherwise, and whenever the model cannot be reached,
the answer stays `unverified`. Outcomes are cached in memory, so a question asked again costs nothing.

## Frontend

`frontend/` is a React + Vite reviewer console:
- **single-answer mode** with an example gallery, verdict banner, risk meter showing the level's thresholds,
  verified correction, step trace with the failing step highlighted, checks, and per-signal contributions;
- **batch mode**: CSV or JSON Lines, chunked to the API limit, results table, CSV export;
- **class report** (teacher dashboard): CSV with optional `student` and `group` columns, or the browser's
  history; stat tiles, ranked bar charts of kinds of mistake and mistakes by topic (one hue, value at the
  bar end, details on hover and keyboard focus, a table view for each), examples per kind that open in the
  single-answer view, per-student and per-assignment tables, a review queue, and CSV/JSON export;
- **live check**: replays an answer as a tutor would stream it, checks each complete step through
  `/v1/score/partial`, and stops at a confirmed wrong step;
- **label** (roadmap phase 12): teachers label batches of real tutor answers blind (no API call, no
  verdict shown); progress stays in the browser and labels are exported as JSONL for
  `python -m experiments.teacher build` ([teacher_study.md](teacher_study.md));
- **history** kept in `localStorage`, exportable as CSV or JSON;
- **feedback** buttons that call `/v1/feedback`;
- **deep links**: `?q=…&a=…&level=…` re-runs a check.

In development, Vite proxies the API, so the app is same-origin. In Docker, nginx does the same.
