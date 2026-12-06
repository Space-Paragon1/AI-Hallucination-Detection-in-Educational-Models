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
| Symbolic core | `symbolic/normalize.py` | Unicode (`−×÷²√π∞`), LaTeX (`\frac`, `\sqrt`, `\boxed`, `\left`, `\int`, `\lim`, `\frac{d}{dx}`), Markdown (bold versus `**` powers), and number words (`infinity`), mapped to one plain dialect |
| | `symbolic/parser.py` | **Safe** parsing (below) |
| | `symbolic/equivalence.py` | expression equivalence (randomized numeric testing at 12 points, symbolic fallback), rounding-aware value comparison, real solution sets (`solveset`), relations between solution sets (equivalent, gained, lost, different), 2×2 systems, display formatting |
| | `symbolic/extract.py` | step segmentation (lines, numbered lists, arrows, sentences), math-span detection inside prose, relation chains (`a = b = c`), final-claim location (`\boxed` > "final answer" > "answer is" > named result > conclusion words > last relation > last informative step) |
| | `symbolic/problem.py` | question → `Problem(kind, unknowns, equations, expr, order, bounds, limit point, goal)` for equations, systems, derivatives, integrals, definite integrals, limits, evaluation and simplification; anything else is `unknown` |
| Verifiers | `verifiers/final_answer.py` | compares the claim with ground truth: full solution sets (missing and extraneous roots), "no solution" and "all reals", ordered pairs, antiderivatives by differentiation (`+ C` warning), limits including ±∞ and DNE (one-sided limits), rounding tolerance for decimals |
| | `verifiers/steps.py` | **equation mode** tracks the solution set through the chain of equations, so `2x = 12 → x = 8` fails, disjunctions (`x = 2 or x = 3`) are grouped, squaring that adds roots is a warning, and recovery after an error is accepted; **expression mode** checks every adjacent pair is equal; arithmetic claims (`18 ÷ 3 = 5`); `d/dx[…]` operators are evaluated, `∫ f dx = F` is checked by differentiation; limits check substitution steps |
| | `features/text_features.py` | surface signals (hedges, overconfidence, self-correction, length, numbers not in the question), used by the model when evidence is missing |
| Core | `core/analysis.py` | runs the above, assigns `correct`, `incorrect`, `flawed_reasoning` or `unverified`, builds the feature vector and per-stage timings |
| | `core/runner.py` | time-boxed execution in a warm `spawn` process pool; on a timeout or crash the workers are killed and the pool is recreated, and the request degrades to `unverified` |
| | `core/risk_model.py` | loads and evaluates the portable JSON model with NumPy; returns probability and per-feature logit contributions |
| | `core/scoring.py` | clips the model probability to the verdict's evidence bounds; uses fixed priors if no model is available |
| | `policy/decision.py` | per-level thresholds → `allow`, `ask_clarifying_or_verify` or `block_and_verify`; reasons and one-sentence guidance |
| API | `main.py`, `routers/`, `services/scorer.py` | FastAPI app factory, v1 and legacy routes, request IDs, `Server-Timing`, limits, CORS |

## Key design decisions

**Proofs bound the model.** The model is trained on synthetic data and can be wrong out of
distribution; a SymPy proof cannot. The verdict therefore defines bounds: `incorrect` [0.90, 1],
`flawed_reasoning` [0.60, 1], `correct` [0, 0.25], `unverified` [0.50, 1]. The model only decides where
proofs are silent, and every response states the bounds that applied. The `unverified` floor means an
answer that could not be checked is never rated more likely right than wrong. Because every review
threshold is below 0.5, it is never allowed automatically.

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

## Frontend

`frontend/` is a React + Vite reviewer console:
- **single-answer mode** with an example gallery, verdict banner, risk meter showing the level's thresholds,
  verified correction, step trace with the failing step highlighted, checks, and per-signal contributions;
- **batch mode**: CSV or JSON Lines, chunked to the API limit, results table, CSV export;
- **history** kept in `localStorage`, exportable as CSV or JSON;
- **feedback** buttons that call `/v1/feedback`;
- **deep links**: `?q=…&a=…&level=…` re-runs a check.

In development, Vite proxies the API, so the app is same-origin. In Docker, nginx does the same.
