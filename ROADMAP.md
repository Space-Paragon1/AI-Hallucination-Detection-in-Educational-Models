# Roadmap: Hallucination Guard → top tier

This roadmap starts from an audit of v0.2 (commit `7bc0add`). Every phase fixes something
the audit found. Phases are ordered so that each one gives the next a trustworthy base.

**Status:** Phases 0–8 are done (latest release v1.2.0). Phases 9–11 are next and free; 12–14 need
money or people; 15–17 are later. Results are in [docs/results.md](docs/results.md).

| Phase | Name | Status |
|---|---|---|
| 0 | Foundation and hygiene | done |
| 1 | Safe symbolic core | done |
| 2 | Verifiers | done |
| 3 | Scoring, policy and API | done |
| 4 | Benchmark and evaluation | done |
| 5 | Frontend | done |
| 6 | Shipping (CI, Docker, docs) | done (phases 0–6 released together as v1.0.0) |
| 7 | Real LLM solutions (ProcessBench) | done (release v1.1.0) |
| 8 | Inequalities | done (release v1.2.0, plus two fixes not yet released) |
| 9 | Coverage of real problems: counting, number theory, solution goals | next (free) |
| 10 | Risk score recalibrated on real solutions | next (free) |
| 11 | More problem types: trig equations, systems of inequalities, integer conditions | next (free) |
| 12 | Teacher-labelled real tutor answers | needs people |
| 13 | Word problems via LLM formalization | needs paid API |
| 14 | LLM-as-judge baseline and hybrid | needs paid API |
| 15 | Matrices and proofs | later |
| 16 | Teacher dashboard | later |
| 17 | Streaming verification | later |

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

### Phase 8 follow-up fixes (not yet released; dev only, test is scored again at the next release)

- [x] gcd and lcm are the number-theory functions of any number of integers. SymPy's `lcm(4, 6, 8)` read
      the third number as a polynomial generator and returned 12 (it is 24). Arguments are evaluated when
      they are numbers of at most 100 digits (`gcd(2^3, 12)`), and anything else is out of scope. On
      ProcessBench dev one detection is lost, and it was right for the wrong reason: `\gcd(6^210^2, 15^4)`
      (meaning 6²·10²) was read as 6^(210²), and the guard said the answer should be 81 (it is 225); it now
      abstains. Dev recall 12.4% → 12.2%, still no false alarm
- [x] Inequality claims: "critical points 2 and 3, so x < 2 or x > 3" is read from the conclusion (the
      setup words had hidden the whole sentence), and "x = 0 is not a solution" is not a claim

## Phase 9: Coverage of real problems (next, free)

- [ ] Counting (permutations, combinations) behind the scope gate
- [ ] Number theory (remainders, gcd, divisibility)
- [ ] "Sum / product / largest of the solutions" goals
- Goal: raise the share of real LLM solutions the guard can decide (8% on ProcessBench) without new false alarms

## Phase 10: Risk score recalibrated on real solutions (next, free)

- [ ] Train or recalibrate the risk model on ProcessBench dev, so the score ranks answers the verifiers
      cannot decide (AUROC is 0.56 on real solutions today)

## Phase 11: More problem types (next, free)

- [ ] Trigonometric equations (periodic solution sets)
- [ ] Systems of inequalities and integer conditions ("the smallest integer x")

## Phase 12: Teacher-labelled real tutor answers (needs people)

- [ ] A few hundred answers from the tutor model actually deployed, labelled by teachers, as the first
      non-synthetic test set; the feedback endpoint and `make retrain` collect it
- [ ] Later at scale (GSM8K / MATH subsets), with inter-annotator agreement

## Phase 13: Word problems via LLM formalization (needs paid API)

- [ ] An LLM translates the problem into equations, which the existing verifiers check, so the LLM
      translates but never judges

## Phase 14: LLM-as-judge baseline and hybrid (needs paid API)

- [ ] An LLM judge as a comparison baseline, and a hybrid where the judge handles problems the verifiers
      cannot parse

## Phase 15: Matrices and proofs (later)

## Phase 16: Teacher dashboard (later)

- [ ] Aggregate error-type analytics across a class

## Phase 17: Streaming verification (later)

- [ ] Verify step by step while the tutor's answer is still being written
