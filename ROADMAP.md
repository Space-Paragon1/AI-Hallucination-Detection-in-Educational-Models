# Roadmap: Hallucination Guard → top tier

This roadmap starts from an audit of v0.2 (commit `7bc0add`). Every phase fixes something
the audit found. Phases are ordered so that each one gives the next a trustworthy base.

**Status:** ✅ = built and released, 🟡 = partly built, ⬜ = not started. Phases 0–11 and 13–17 are done
(latest release v1.11.0). Phase 12's tooling and an AI-labelled stand-in are done; its labels need teachers. Results are in [docs/results.md](docs/results.md).

| | Phase | Name | Status |
|---|---|---|---|
| ✅ | 0 | Foundation and hygiene | done |
| ✅ | 1 | Safe symbolic core | done |
| ✅ | 2 | Verifiers | done |
| ✅ | 3 | Scoring, policy and API | done |
| ✅ | 4 | Benchmark and evaluation | done |
| ✅ | 5 | Frontend | done |
| ✅ | 6 | Shipping (CI, Docker, docs) | done (phases 0–6 released together as v1.0.0) |
| ✅ | 7 | Real LLM solutions (ProcessBench) | done (release v1.1.0) |
| ✅ | 8 | Inequalities | done (release v1.2.0; two follow-up fixes in v1.3.0) |
| ✅ | 9 | Coverage of real problems: counting, number theory, solution goals | done (release v1.3.0) |
| ✅ | 10 | Risk score recalibrated on real solutions | done (release v1.4.0) |
| ✅ | 11 | More problem types: trig equations, systems of inequalities, integer conditions | done (release v1.5.0) |
| 🟡 | 12 | Teacher-labelled real tutor answers | tooling done (release v1.9.0); 100 answers labelled by two AI models as a stand-in; **left:** labels need teachers |
| ✅ | 13 | Word problems via LLM formalization | done (release v1.10.0) |
| ✅ | 14 | LLM-as-judge baseline and hybrid | done (experiment; the app is unchanged) |
| ✅ | 15 | Matrices and proofs | done (release v1.7.0) |
| ✅ | 16 | Teacher dashboard | done (release v1.6.0) |
| ✅ | 17 | Streaming verification | done (release v1.8.0) |

## Audit of v0.2: what was actually wrong

| # | Finding | Evidence | Severity |
|---|---------|----------|----------|
| A1 | **Reported metrics are an artifact of leakage.** The dev split shares 93/96 questions and 71/96 exact (question, answer) pairs with train. Algebra data is 10 equations × 10 identical copies × 3 fixed templates. | `probe.py`: unique dev pairs = 54/96 | Critical (research validity) |
| A2 | **Remote code execution.** `sympy.parse_expr` calls `eval()` on text from the public `/score` endpoint. Comments claimed "no eval". `().__class__.__name__` evaluates. | `parse_expr("().__class__.__name__") → 'tuple'` | Critical (security) |
| A3 | **Unbounded compute.** No input-size limits or timeouts; `9**9**9` or a hard `simplify`/`limit` call can hang a worker indefinitely. | code review | High |
| A4 | **Step checker passes wrong steps.** Equivalence falls back to 10 fixed sample points; `2x = 12 → x = 8` is judged consistent. | `check_step_consistency("2x = 12 -> x = 8") → (1, ...)` | High |
| A5 | **Only the variable `x` is supported.** `Solve for y: 3y+2=11`, answer `y = 4` (wrong) → risk 0.20, *allow*. | probe | High |
| A6 | **Missing roots undetected.** `x²−5x+6=0`, answer `x = 2` → *allow*. | probe | High |
| A7 | **Natural-language calculus unparsed.** "Find the derivative of x^3" → correct and wrong answers get the same 0.55. | probe | High |
| A8 | **Prose/LaTeX steps ignored.** "Subtract 4: 2x = 6. Divide by 2: x = 4." → step check never runs; `\boxed{}` / `\frac` unsupported. | probe | Medium |
| A9 | **Double-counted student level.** Level adjusts the risk *and* the thresholds, so risk isn't a probability of anything. | `scoring.py`, `decision.py` | Medium |
| A10 | **Fabricated uncertainty in the UI.** The "±2% confidence band" is a constant, not a model output. Frontend thresholds don't match per-level policy. | `ResultCard.jsx` | Medium |
| A11 | **Tests mutate real data.** Running `pytest` appends to `backend/data/feedback.jsonl`. | `git status` after tests | Medium |
| A12 | **Pickled model artifacts** (unsafe to load from untrusted sources, sklearn-version-locked, git-ignored → fresh clones run heuristic-only). | `model_store.py` | Medium |
| A13 | No CI, no lint, no pinned tooling, duplicate dataset/generator at repo root, Python 3.9 system interpreter vs "3.10+" docs, `allow_origins=*` with credentials. | repo | Low |

## Guiding principles

1. **Honest numbers over pretty numbers.** Every metric is reported on problem-disjoint splits
   with confidence intervals, and the before/after comparison runs on the same benchmark.
2. **Symbolic evidence first, statistics second.** When SymPy can *prove* an answer wrong, say so and
   show the proof (expected vs. observed, failing step). The ML model handles only what proofs can't.
3. **Safe by construction.** Untrusted math text never reaches `eval` unvalidated; all symbolic
   work is size-bounded and time-boxed.
4. **Explanations a teacher can act on.** Localize the first bad step and offer a verified correction.

---

## Phase 0: Foundation and hygiene
- [x] Python 3.12 venv; `pyproject.toml` with ruff + pytest config; split runtime/dev requirements
- [x] Tests isolated from real data (feedback path configurable via `HG_FEEDBACK_PATH`, tmp in tests)
- [x] Remove root-level duplicates; move screenshots into `docs/assets/`
- [x] Central settings module (env-driven: CORS origins, limits, timeouts, paths)

## Phase 1: Safe, general symbolic core (fixes A2, A3, A5, A8)
- [x] `symbolic/normalize.py`: Unicode (`−×÷²√·`), LaTeX (`\frac`, `\sqrt`, `\cdot`, `\boxed`, `\left(`, `$…$`), Markdown
- [x] `symbolic/parser.py`: whitelist-validated parsing (identifiers, characters, length, exponent
      size, node count) with a restricted namespace; raises `MathParseError` instead of evaluating code
- [x] `symbolic/equivalence.py`: equivalence by randomized numeric testing + symbolic fallback;
      solution-set equality for equations
- [x] `symbolic/extract.py`: step segmentation (arrows, newlines, sentences, "so/therefore"),
      final-answer extraction (`\boxed`, "answer is", `x = …`, multiple roots, `±`), variable detection

## Phase 2: Verifiers 2.0 (fixes A4, A5, A6, A7)
- [x] Structured `Check` results: `pass | fail | inconclusive`, expected vs. observed, step index
- [x] Equation verifier: solves the question (linear, quadratic, rational, 2×2 systems; any variable),
      compares full solution sets → detects wrong, missing, and extraneous roots; emits a correction
- [x] Step verifier: solution-set-preserving step check (fixes A4), expression-chain check, and
      pure-arithmetic claim check (`5·4 = 24`); localizes the *first* invalid step
- [x] Calculus verifier: natural language + `d/dx` + LaTeX `\int`/`\lim`; derivatives, indefinite
      (up to a constant) and definite integrals, limits (incl. ±∞, DNE); emits the correct result
- [x] Expression-evaluation verifier ("Evaluate 3(4−7)+2")

## Phase 3: Principled scoring, policy and API (fixes A3, A9, A12)
- [x] Analysis pipeline → `verdict` (`correct | incorrect | unverified`) + evidence
- [x] Risk = calibrated P(hallucination), *level-independent*; evidence bounds the ML score
      (proven wrong ⇒ floor; fully verified ⇒ ceiling). Student level affects policy thresholds only
- [x] Model shipped as **portable JSON** (logistic regression + isotonic calibration), no pickles;
      per-feature contributions returned for explainability; model metadata (version, data hash, metrics)
- [x] API v1: `/v1/score`, `/v1/score/batch`, `/v1/feedback`, `/v1/meta`, `/health`; legacy routes kept
- [x] Input limits, time-boxed verification in a worker-process pool (hung SymPy work is killed)
- [x] Request IDs, timing, structured errors, restricted CORS

## Phase 4: Benchmark and evaluation (fixes A1)
- [x] Procedural benchmark generator: 9 problem families, realistic misconception-based error
      injectors that propagate errors consistently through later steps, 6 surface styles (arrow chains,
      prose, numbered, LaTeX, terse, chatty-LLM markdown); hedging added to correct *and* wrong answers
      so hedge words aren't a label shortcut
- [x] Problem-disjoint train/dev/test splits + **OOD test** (held-out problem families and a held-out style)
- [x] Hand-authored challenge set in realistic LLM-tutor voice
- [x] Baselines on identical data: v0.2 system (run from its git commit), text-only ML,
      verifiers-only, full hybrid
- [x] Metrics: AUROC, AUPRC, catch rate (recall), **false-block rate** on correct answers, ECE, Brier,
      decisive-verdict coverage, per-family/per-error recall, bootstrap 95% CIs, latency p50/p95
- [x] Auto-generated `docs/results.md`

## Phase 5: Product-quality frontend (fixes A10)
- [x] Verdict banner, real risk gauge (no fabricated band), evidence checklist, step trace with
      the failing step highlighted, verified-correction panel, feature-contribution chart
- [x] Example gallery, level-aware thresholds from `/v1/meta`, history persisted locally, CSV/JSON export
- [x] Batch mode (paste/upload JSONL or CSV → table → export)
- [x] `VITE_API_BASE` config, accessibility pass (labels, `aria-live`, keyboard)

## Phase 6: Shipping (fixes A13)
- [x] GitHub Actions CI: ruff, pytest (with coverage), benchmark regression gate, frontend lint + build,
      Docker build + smoke test (`.github/workflows/ci.yml`; first run pending)
- [x] Multi-stage Docker images + `docker-compose.yml` (API + static web; verified: health, scoring, batch,
      feedback volume, timeouts, CORS, CSP, non-root user)
- [x] Makefile overhaul (`setup`, `lint`, `test`, `benchmark`, `train`, `evaluate`, `report`, `up`)
- [x] README rewrite with honest results; updated model card, datasheet, architecture, technical report

## Phase 7: Real LLM solutions (done, released as v1.1.0)

- [x] ProcessBench (3,400 real LLM solutions, expert step labels) converted, split by problem into dev (30%)
      and test (70%); test scored once per release and frozen
- [x] Error analysis on dev only: scope gate, arithmetic checks in any problem with guards for prose,
      hypotheses, lines marked false, rounding and integer division; case analysis across lines
- [x] Factorial, binomial, gcd, lcm, floor and ceiling, with argument caps checked before evaluation
- [x] `unverified` risk held in [0.50, 0.59]: always reviewed, never allowed or blocked
- [x] Held-out test: error verdicts right 64.3% → 88.2%, correct solutions blocked 54.0% → 2.3%, wrong
      solutions labelled correct 4 → 0. Coverage is 7.8%, and that is the next problem

## Phase 8: Inequalities (done, released as v1.2.0)

- [x] Inequality verifier: exact solution sets over the reals; claims as relations, compounds, unions,
      interval notation, "no solution", "all real numbers (except c)" and `x ≠ c`; endpoint-level feedback
      (reversed sign, endpoint inclusion); steps exact for a linear inequality, a case or one half of a
      compound otherwise
- [x] Inequality evaluation set (`data/inequalities/`): linear, compound, absolute-value and quadratic
      families with misconception errors; held-out split scored once (a specification test, see results)
- [x] Limits written "lim x → a of f(x)" no longer read "of" as `o·f`
- [x] Integer-division exemption narrowed to whole-count language ("6 full rotations", "at most"), found by
      a leave-one-out ablation of every arithmetic guard on ProcessBench dev; claims the writer calls "not
      correct" are skipped. Dev recall 12.0% → 12.4%, still no false alarm
- [x] Display: a verified final answer is shown in the tutor's own form, and expressions print as in a
      textbook (`x(x cos(x) + 2 sin(x))`)
- [x] ProcessBench held-out: error verdicts right 87.9%, correct solutions blocked 2.4%, coverage 8.1%
      (v1.1.0: 88.2%, 2.3%, 7.8%). No ProcessBench dev problem is a plain inequality, so the new verifier
      does not change these numbers

### Phase 8 follow-up fixes (released in v1.3.0)

- [x] gcd and lcm are the number-theory functions of any number of integers. SymPy's `lcm(4, 6, 8)` read
      the third number as a polynomial generator and returned 12 (it is 24). Arguments are evaluated when
      they are numbers of at most 100 digits (`gcd(2^3, 12)`), and anything else is out of scope. On
      ProcessBench dev one detection is lost, and it was right for the wrong reason: `\gcd(6^210^2, 15^4)`
      (meaning 6²·10²) was read as 6^(210²), and the guard said the answer should be 81 (it is 225); it now
      abstains. Dev recall 12.4% → 12.2%, still no false alarm
- [x] Inequality claims: "critical points 2 and 3, so x < 2 or x > 3" is read from the conclusion (the
      setup words had hidden the whole sentence), and "x = 0 is not a solution" is not a claim

## Phase 9: Coverage of real problems (done, released as v1.3.0)

A new problem kind, `value`: one exact number derived from the question. It is tried only when no other
kind applies, so no existing verdict changes, and it has its own scope gate.

- [x] Number theory: gcd and lcm, remainders (integers, base-b numbers, polynomials by a linear divisor),
      units / tens / last-k digits, largest and smallest prime factor, sum of distinct prime factors, number
      and sum of divisors. An exact integer evaluator (recursive descent, no `eval`) with size limits
- [x] Goals over solutions: sum, product, positive difference, largest, smallest, positive, number of
      solutions; abstains when repeated or complex roots make the goal ambiguous. Expressions given
      equations or a 2×2 system ("if 3x + 7 = 22, what is 2x − 1?", "the product of x and y")
- [x] Function values and compositions (`f(g(3))`, `sqrt(f(f(1)))`), and minimum / maximum values (checked
      to be attained, optionally on an interval)
- [x] Counting in the plain textbook forms only: arrangements of a word's letters, n people in a row or
      around a table with rotations equivalent, a committee of k from n, k distinct offices. Real counting
      questions nearly always add a condition (adjacent seats, reflections, "at least one teacher"); those
      stay unverified, and need the formalization of Phase 13
- [x] Step checks for value problems: every relation among the unknowns must hold at a solution of the
      question's equations (exact, by polynomial gcd), and every rewrite of an optimised expression must
      equal it. Hypothetical, substituted and rejected lines and indexed unknowns (`x_1 + x_2`) are skipped
- [x] Also: LaTeX shorthand (`\frac12`, `\dfrac4{\sqrt{24}}`, `\log_2 8`, `\log_2 2^5`); back-to-back display
      blocks are separate lines; a true identity (`x² − 5x + 6 = (x − 2)(x − 3)`) is no longer judged as an
      equation step; "round table" no longer switches off the arithmetic check
- [x] Evaluation set (`data/values/`, seed 2028): eight families with misconception errors, 1,278 dev and
      1,920 test answers. Test, scored once: every answer decided, no correct answer blocked, 98.4% of wrong
      answers blocked (a specification test, as for inequalities)
- [x] ProcessBench dev: coverage 8.8% → 11.0%, still no false alarm. Held-out test, v1.2.0 → v1.3.0:
      coverage 8.1% → 9.4%, wrong solutions blocked 9.1% → 9.4%, error verdicts right 87.9% → 87.2%, correct
      solutions blocked 2.4% → 2.6% (within the confidence interval), and **one wrong solution labelled
      `correct`** (0 before). Dev shows how this happens: a step that drops a root (`y = √36 = 6`) before a
      right final number. The step check only asks that a relation hold at *some* solution, so it passes

## Phase 10: Risk score recalibrated on real solutions (done, released as v1.4.0)

- [x] A review model, trained on the 855 ProcessBench dev solutions the verifiers leave unverified (logistic
      regression on the existing features, Platt-calibrated on out-of-fold predictions grouped by problem),
      places each unverified answer inside the review band [0.50, 0.59] by how likely it is to be wrong.
      Nothing but a proof allows or blocks, so no verdict or action changes; the review queue gets an order.
      Grouped-CV on dev: AUROC among unverified 0.49 → 0.76 (0.64–0.83 within each source, so it is not
      only telling easy competitions from hard ones). Held-out test: system AUROC 0.573 → **0.757**
      [0.736, 0.778], every verdict count unchanged
- [x] Reasons follow the side of the average a feature is on, so a long answer is not described as
      "shows little or no work"; feature reasons are shown only when the model leans towards "wrong".
      The batch view sorts by risk ("highest risk first")
- [x] Should a `correct` verdict with few checked steps be trusted less? Measured on dev: 3 of 25 `correct`
      verdicts are wrong (12%, 95% CI 4–30%), and neither the share of checked steps (0.00, 0.27, 0.86 for
      the three) nor any other feature separates them. Any calibrated value in that range keeps the action
      at "allow" for every student level, so the policy is unchanged. Deciding this needs labelled tutor
      answers (Phase 12), not 25 competition solutions

## Phase 11: More problem types (done, release v1.5.0)

- [x] Trigonometric equations (periodic solution sets): sin, cos and tan equations (linear, double angle,
      quadratic in one function) solved with SymPy and stored as residues modulo a common period, so
      families (`π/6 + 2kπ`, `(-1)^k π/6 + kπ`, `±2π/3 + 2kπ`) and lists of angles on an interval compare as
      sets. Degrees are read from `°`, the word "degrees" or bounds such as 360, and an answer in degrees to a
      question in radians is caught. Without an interval or "general solution", a correct partial list is
      left unverified. Steps: every solution set a step states must be a subset or superset of the truth
- [x] Systems of inequalities ("x + 1 > 3 and 2x − 5 ≤ 7", "satisfy both", compound written with "and"):
      solved as the intersection; a step may state one inequality's solution or several together
- [x] Integer conditions ("the smallest integer x such that …", "how many positive integers …", "the sum of
      the integers …"), answered from the integer points of the solution set; a step that keeps those
      integers ("x > 5, so x ≥ 6") is valid
- [x] Arithmetic written in degrees (`180° − 30° = 150°`, `sin 30 = 1/2`): a claim is false only if it is
      false under every reading of the degree signs
- [x] A superset step must keep the solution's own boundary points (`−3/2 ≤ x ≤ 19/2` for `|x − 3| ≤ 9/2`
      was accepted as "one half of a compound")
- [x] Two generated evaluation sets (`data/trig/`, `data/conditions/`), dev fixed until perfect, test scored
      once. ProcessBench dev: coverage 11.0% → 11.7%, wrong solutions blocked 13.0% → 13.5%, no false alarm

## Phase 12: Teacher-labelled real tutor answers (tooling done in v1.9.0; labels need teachers)

Protocol and guide for teachers: [docs/teacher_study.md](docs/teacher_study.md).

- [x] Collect answers: import tutor logs (CSV, JSONL, JSON), or generate them with any OpenAI-compatible
      server (a local Ollama model costs nothing); contact details removed, names redacted from a list,
      duplicates dropped, kept in git-ignored `data/teacher/`
- [x] Per-teacher batches with overlap (each answer to 2+ teachers, balanced load) that never carry the
      system's verdict
- [x] "Label" tab: blind labelling (correct / wrong answer / right answer with a wrong step / not sure, plus
      the first wrong step), keyboard shortcuts, progress kept in the browser, JSONL export; no API calls
- [x] Agreement: Krippendorff's alpha (checked against Krippendorff's published example), Cohen's kappa
      per pair, first-wrong-step agreement; anonymized report
- [x] Gold labels by agreement or majority, an adjudication queue for the rest, a 30/70 dev/test split by
      problem; the splits use the ProcessBench format, so `eval_processbench` and `streaming_eval` run on
      them, and `retrain_from_feedback --teacher-dev` trains on dev only
- [x] Stand-in: 100 generated tutor answers labelled by two AI models, kept apart from teachers' labels. Held out (74):
      6 of 18 wrong answers blocked, 0 of 56 correct ones ([details](docs/teacher_study.md#ai-labelled-round-december-2026))
- [ ] A few hundred answers from the tutor model actually deployed, labelled by teachers, as the first
      non-synthetic test set (needs teachers)
- [ ] Later at scale (GSM8K / MATH subsets), with inter-annotator agreement

## Phase 13: Word problems via LLM formalization (done, release v1.10.0)

- [x] A small program language for the translation (`name = expression`, `unknown x`, `equation: … = …`,
      `answer = …`), run without `eval` as exact numbers, with limits on size and exponents; the system's own
      solver computes the answer, so the LLM translates but never judges
- [x] Grounding: a translation that uses a number the question does not state (in digits, words, or a unit
      conversion such as 60 minutes per hour) is refused
- [x] Agreement: the question is translated several times (default 3) and used only if every translation
      runs and all agree on the value; otherwise the answer stays unverified
- [x] Claude through the Anthropic SDK, or any OpenAI-compatible endpoint; off unless configured; translations
      checked in the verification workers under their time limit, and cached
- [x] Evaluation script for the 122 ProcessBench GSM8K dev answers: coverage, wrong answers blocked, right
      answers wrongly blocked, precision of "correct" verdicts, and a sweep of the agreement rule (dev only);
      every model reply cached so results can be reproduced without the model
- [x] Paid calls through the Message Batches API (half price) with a ledger and a hard budget
- [x] Run with Claude Haiku 5.5: on dev, wrong answers blocked went from 8% to 87% with no correct answer blocked; the
      strictest rule (3 of 3 agree) was kept. Held-out (278 answers, scored once): 2.7% to 78.2% of wrong answers
      blocked, 3.8% of correct answers blocked, 95.1% of `correct` verdicts right

## Phase 14: LLM-as-judge baseline and hybrid (done; an experiment, the app is unchanged)

- [x] An LLM judge as a comparison baseline, and a hybrid where the judge handles problems the verifiers
      cannot parse (`experiments/judge.py`, Claude Haiku 5.5)
- [x] Held-out ProcessBench, scored once (2,439 solutions), strict threshold chosen on dev: the judge alone blocks
      89.0% of wrong and 2.3% of correct solutions; the hybrid 89.5% and 5.0%. The hybrid is not better than the
      judge, so it was not added to the app
- [x] Repeated on 1,200 held-out answers from the generated sets, which the model cannot have seen in training: the judge
      blocks 93.0% of wrong and 2.0% of correct answers at the same threshold (the mistakes there are injected; real
      tutor mistakes need phase 12's teacher-labelled set)

## Phase 15: Matrices and proofs (done, release v1.7.0)

- [x] Matrix literals in brackets (`[[1, 2], [3, 4]]`), semicolon rows (`[1 2; 3 4]`), row-per-line text and
      LaTeX `pmatrix`/`bmatrix`/`vmatrix`, masked before the text is normalized; a small exact evaluator for
      named matrices with sums, products, scalar multiples, powers, `^T`, `^(-1)`, `I`, `det`, `tr`, `rank`
      and `adj`, which reports products whose sizes do not match and singular inverses as undefined
- [x] Matrix questions: an expression (AB, 2A − B, A^T B, A^(-1)) or the determinant, inverse, transpose, trace,
      rank or eigenvalues of one matrix; "AB is not defined" and "A has no inverse" are answers; complex
      eigenvalues and symbolic entries stay unverified
- [x] Wrong answers matched against named misconceptions: entry-by-entry products, BA for AB, ad + bc,
      cofactor signs, the adjugate not divided by the determinant, swap without negation (and the reverse),
      reciprocals of entries, a transpose left unchanged, diagonal entries as eigenvalues, the trace as the
      sum of all entries; steps that state a matrix or determinant are checked
- [x] Proofs of identities ("prove / show / verify that L = R"): every link of the chain must be an identity,
      and the valid links must join the two sides (restating the question is not a link); a failing link
      gets a counterexample, and known slips (a power or square root of a sum split term by term,
      sin 2u = 2 sin u, the reciprocal of a sum) are named; calling a true identity false is incorrect
- [x] Two kinds of mistake for the class report ("Matrix rule misapplied", "Algebra rule misapplied") and
      two topics (Matrices, Proofs of identities)
- [x] Generated evaluation sets `data/matrices/` (four families) and `data/identities/` (three families),
      dev and test disjoint by question; no verdict changed on any earlier dev split or on ProcessBench dev

## Phase 16: Teacher dashboard (done, release v1.6.0)

- [x] Aggregate error-type analytics across a class: `POST /v1/report` scores a class's answers (with
      optional student and assignment labels, never stored) and returns topics, kinds of mistake with
      examples, per-student and per-assignment counts, and a review queue; the "Class report" tab shows
      them with stat tiles, ranked bar charts (each with a table view) and CSV/JSON export
- [x] Kinds of mistake (`categories` on every score response): named from the checks, never changing a
      verdict; on the generated dev sets every generator error type maps to the expected kind (a reversed
      sign, an endpoint, a missing root, a quadrant, an out-of-range angle, degrees for radians, a
      differentiation step), and the rest to "wrong final answer" or "invalid step"
- [x] Found while building it: a general solution written "…, k an integer" (no parentheses) was not read

## Phase 17: Streaming verification (done, release v1.8.0)

- [x] Verify step by step while the tutor's answer is still being written: `core/streaming.py` checks the
      complete steps of a partial answer (a step ends at a line break, sentence end, arrow or semicolon with
      no bracket, `$` or LaTeX environment open) and runs only the step checks; lost roots wait for the
      final answer
- [x] Provisional and confirmed alerts: confirmed once a later step is complete, and in a paragraph that
      substitutes or checks values only once the paragraph has closed (on ProcessBench dev this removed the
      only false alert, a value substituted in order to be rejected)
- [x] `POST /v1/score/partial` (stateless, `recommendation: continue | stop | finished`) and the
      `/v1/stream` WebSocket (start, chunks, end → progress messages and a final score); nginx and the Vite
      dev server proxy WebSockets
- [x] "Live check" tab: replays an answer as it is written, shows each step as it is checked, and stops
      the tutor at a confirmed error
- [x] `experiments/streaming_eval.py`: replays every answer step by step and measures early catches,
      the share written at the alert, false alerts and agreement with the finished verdict

## After phase 17: fixes and more question types

- [x] v1.10.1: a plain `log` is read as base 10 or natural, whichever the question means (`log(100) = 2`)
- [x] v1.11.0: sums and counts over a range, sequences, number bases, trigonometric values from a quadrant, k-letter
      words; factored answers must be fully factored, rationalized ones free of roots below (`data/school/`, seven families)
