# Reproducing the results

Everything in [results.md](results.md) is produced by the scripts in `experiments/`. Run them in
order with `make reproduce`, or step by step:

| Step | Command | Output |
|---|---|---|
| 1. Generate HG-Bench | `make benchmark` | `data/benchmark/*.jsonl`, `manifest.json` (counts, hashes, leakage audit) |
| 2. Verify every answer | `make featurize` | `experiments/cache/<split>.<code-hash>.jsonl` |
| 3. Rebuild v0.2 | `make baseline` | `experiments/cache/legacy_v02/` (v0.2 code, its trained model, its scores) |
| 4. Train and calibrate | `make train` | `backend/models/risk_model.json`, `experiments/results/train_results.json` |
| 5. Evaluate | `make evaluate` | `experiments/results/metrics.json`, `experiments/results/predictions/` |
| 6. Report | `make report` | `docs/results.md`, `docs/assets/results-*.png` |

Total time on a laptop (8 cores) is about two minutes, most of it the v0.2 baseline training on first run.

## Determinism

- The benchmark generator is seeded (`--seed 2026`); `tests/test_benchmark.py` checks that two runs
  produce identical data, and the manifest records a SHA-256 per split.
- Verification results are cached under a hash of the verifier source code
  (`backend/app/symbolic`, `verifiers`, `features`, `core/analysis.py`), so a code change invalidates the
  cache automatically, and an unchanged tree never recomputes.
- Training uses fixed seeds. Logistic regression and isotonic regression are deterministic.
- Bootstrap intervals use a fixed generator seed.
- The exact package versions used for the published results are in `requirements-lock.txt`.

## The v0.2 baseline

`experiments/baselines/legacy_v02.py` runs `git archive 7bc0add` into the cache, then runs v0.2's own
`merge_datasets.py` and `train.py` (as its `run_all.sh` did), and scores our splits with v0.2's `/score`
logic, `max(ML risk, heuristic risk)`, **in a separate Python process** that imports nothing from v1.
v0.2's parser evaluates input with `eval`. That is acceptable only because the inputs are our own
benchmark files. Each example runs under a 5-second alarm because v0.2 had no timeouts.

All systems, v0.2 included, are scored with the same v1 policy thresholds, so differences come from the
risk scores alone.

## Systems and ablations

| System | What it is | Question it answers |
|---|---|---|
| `legacy_v02` | the previous system | how much did v1 improve? |
| `text_only` | calibrated logistic regression on the 9 surface features | can tone or format alone detect errors? |
| `final_answer_only` | verdict from the final-answer check only | what does step checking add? |
| `verifiers_only` | v1 verdicts mapped to fixed priors, no learned model | what does the model add? |
| `model_only` | calibrated model without evidence bounds | what do the bounds add? |
| `hybrid` | v1 as deployed | |

## Metrics

- **AUROC / AUPRC**: ranking quality, threshold-free.
- **Blocked (catch rate)**: share of hallucinated answers with risk ≥ the level's block threshold.
- **Falsely blocked**: share of *correct* answers with risk ≥ the block threshold. This is the cost a
  student or teacher actually pays.
- **Flagged**: the same, at the review threshold.
- **ECE** (10 equal-width bins) and **Brier**: calibration.
- **95% CIs**: 1,000 bootstrap resamples of whole problems (each problem contributes about 4 answers,
  so resampling answers would understate the uncertainty).
- **Coverage**: share of answers for which the verifiers reached a decision.
- **Latency**: `POST /v1/score` end to end through the real app in process mode, 300 sequential requests.

## Protocol and what was frozen

Verifier development and error analysis used `train`, `dev` and `dev_ood` only. The held-out splits were
evaluated once, and that run is kept as `experiments/results/metrics_frozen_v1.0.0.json` (with its
predictions). It is the source of every headline number. The errors it revealed were fixed afterwards,
and `metrics.json` (current code) is reported separately and labelled as not held-out.

## Real LLM solutions (ProcessBench)

| Step | Command | Output |
|---|---|---|
| 1. Download and convert | `make processbench` | `data/external/pb_dev.jsonl`, `pb_test.jsonl` (not committed) |
| 2. Error analysis on dev | `make eval-real` | `experiments/results/processbench_pb_dev.json` |
| 3. Held-out run, once per release | `python -m experiments.external.eval_processbench --split pb_test --freeze vX.Y.Z` | `experiments/results/processbench_pb_test_vX.Y.Z.json` |

- The download is pinned to a dataset revision and each file's SHA-256 is checked.
- Splits are by problem: a solution is in dev if the first 12 hex digits of the SHA-256 of its normalized
  question, taken mod 1000, are below 300. Several solutions to one problem are never split across dev and test.
- `--freeze` refuses to overwrite an existing file. Test is reported in aggregate only. Individual test
  solutions are not inspected, so they cannot drive a fix.
- Since v1.4.0 dev also trains the review model (`python -m experiments.train_review`, run by `make
  train`). Its dev metrics come from 5×5-fold cross-validation grouped by problem; `eval_processbench
  --split pb_dev` marks its own AUROC as in-sample and prints the cross-validated one beside it.
- Metrics: coverage (verdict other than `unverified`), precision of error verdicts, errors and correct
  solutions blocked or flagged at the default thresholds, AUROC of the risk, and the ProcessBench F1
  (harmonic mean of accuracy on wrong solutions, with the first wrong step located exactly, and on correct
  solutions), with cluster-bootstrap CIs over problems.

## Inequalities

| Step | Command | Output |
|---|---|---|
| 1. Generate (seed 2027) | `python -m experiments.benchmark.inequalities` | `data/inequalities/ineq_dev.jsonl`, `ineq_test.jsonl`, `manifest.json` |
| 2. Development | `make eval-ineq` | `experiments/results/inequality_ineq_dev.json` |
| 3. Held-out run, once per release | `python -m experiments.external.eval_processbench --split ineq_test --freeze vX.Y.Z` | `experiments/results/inequality_ineq_test_vX.Y.Z.json` |

The same evaluation script and metrics as ProcessBench, without the step-location metrics (the generated
answers have no expert step labels). The set is separate from HG-Bench and is not used to train the risk
model.

## Value problems

| Step | Command | Output |
|---|---|---|
| 1. Generate (seed 2028) | `python -m experiments.benchmark.values` | `data/values/value_dev.jsonl`, `value_test.jsonl`, `manifest.json` |
| 2. Development | `make eval-values` | `experiments/results/value_value_dev.json` |
| 3. Held-out run, once per release | `python -m experiments.external.eval_processbench --split value_test --freeze vX.Y.Z` | `experiments/results/value_value_test_vX.Y.Z.json` |

As for inequalities: same script and metrics, no step-location metrics, not used for training.

## Trigonometric equations, systems and integer conditions

| Step | Command | Output |
|---|---|---|
| 1. Generate (seeds 2029, 2030) | `python -m experiments.benchmark.trig`, `python -m experiments.benchmark.conditions` | `data/trig/trig_{dev,test}.jsonl`, `data/conditions/cond_{dev,test}.jsonl`, manifests |
| 2. Development | `make eval-trig`, `make eval-cond` | `experiments/results/trig_trig_dev.json`, `conditions_cond_dev.json` |
| 3. Held-out run, once per release | `python -m experiments.external.eval_processbench --split trig_test --freeze vX.Y.Z` (and `cond_test`) | `experiments/results/trig_trig_test_vX.Y.Z.json`, `conditions_cond_test_vX.Y.Z.json` |

Same script and metrics, not used for training.

## Matrices and proofs of identities

| Step | Command | Output |
|---|---|---|
| 1. Generate (seeds 2031, 2032) | `python -m experiments.benchmark.matrices`, `python -m experiments.benchmark.identities` | `data/matrices/matrix_{dev,test}.jsonl`, `data/identities/identity_{dev,test}.jsonl`, manifests |
| 2. Development | `make eval-matrix`, `make eval-identity` | `experiments/results/matrix_matrix_dev.json`, `identity_identity_dev.json` |
| 3. Held-out run, once per release | `python -m experiments.external.eval_processbench --split matrix_test --freeze vX.Y.Z` (and `identity_test`) | `experiments/results/matrix_matrix_test_vX.Y.Z.json`, `identity_identity_test_vX.Y.Z.json` |

Same script and metrics, not used for training.

## School questions

| Step | Command | Output |
|---|---|---|
| 1. Generate (seed 2033) | `python -m experiments.benchmark.school` | `data/school/school_dev.jsonl`, `school_test.jsonl`, `manifest.json` |
| 2. Development | `make eval-school` | `experiments/results/school_school_dev.json` |
| 3. Held-out run, once per release | `python -m experiments.external.eval_processbench --split school_test --freeze vX.Y.Z` | `experiments/results/school_school_test_vX.Y.Z.json` |

As for the other generated sets: same script and metrics, no step-location metrics, not used for training.

## Teacher-labelled real tutor answers

See [teacher_study.md](teacher_study.md) for the protocol. No teacher labels have been collected yet; labels given by AI models are a separate set (`build --ai`,
splits `ai_dev` and `ai_test`, results `ai_labels_*.json`).

| Step | Command | Output |
|---|---|---|
| Collect | `python -m experiments.teacher import LOGS.csv` or `... generate QUESTIONS.txt --model M` | `data/teacher/pool.jsonl` |
| Batches | `python -m experiments.teacher batch --annotators t1,t2,t3 --overlap 2` | `data/teacher/batches/<code>_<nn>.jsonl` |
| Label | UI "Label" tab, exported to `data/teacher/labels/` | `labels-<batch>-<code>.jsonl` |
| Build | `python -m experiments.teacher build` (`make teacher-status`) | `data/teacher/teacher_{dev,test}.jsonl`, `adjudication_queue.jsonl`, `experiments/results/teacher_agreement.json` |
| Evaluate | `python -m experiments.external.eval_processbench --split teacher_dev` (test: once per release, `--freeze`) | `experiments/results/teacher_{split}[_{tag}].json` |

## Word problems and the LLM judge (paid model calls)

| Step | Command | Output |
|---|---|---|
| Spending so far | `python -m experiments.llm_batch` | the ledger, against the budget `HG_LLM_BUDGET_USD` (default $2.00) |
| Word problems, development | `python -m experiments.formalize_eval --split pb_dev --model claude-haiku-5-5` | `experiments/results/formalize_pb_dev.json` |
| Word problems, held-out, once per release | `... --split pb_test --freeze vX.Y.Z` | `experiments/results/formalize_pb_test_vX.Y.Z.json` |
| Judge and hybrid, development | `python -m experiments.judge --split pb_dev` | `experiments/results/judge_pb_dev.low.json` |
| Judge and hybrid, held-out, once per release | `python -m experiments.judge --split pb_test --freeze vX.Y.Z` | `experiments/results/judge_pb_test_vX.Y.Z.json` |
| Judge on unseen problems, held-out, once per release | `python -m experiments.judge --split gen_test --freeze vX.Y.Z` (trial: `gen_dev`) | `experiments/results/judge_gen_test_vX.Y.Z.json` |

The key is `ANTHROPIC_API_KEY`, from the environment or the git-ignored `.env`. Requests go through the Message
Batches API at half price; a batch that could take the total over the budget is refused before it is sent. Replies are
kept in the git-ignored `data/llm/`, so a rerun costs nothing (`--offline` never calls the model).

## Streaming verification

| Step | Command | Output |
|---|---|---|
| Development | `python -m experiments.streaming_eval --split dev --split pb_dev` (any dev split) | `experiments/results/streaming_{split}.json` |
| Held-out run, once per release | `python -m experiments.streaming_eval --split pb_test --freeze vX.Y.Z` (and the other test splits) | `experiments/results/streaming_{split}_vX.Y.Z.json` |

Each answer is replayed in growing prefixes, one per step boundary (the checked part only changes there),
and the first provisional and confirmed alerts are compared with the finished verdict and the label. Not
used for training.

## Feedback loop

```bash
make retrain               # candidate model from backend/data/feedback.jsonl
make retrain PROMOTE=1     # deploy it if it is no worse on dev and challenge
```

`experiments/retrain_from_feedback.py`:
1. deduplicates labels, keeping the latest per (question, answer);
2. re-verifies them and writes **disagreements** between teacher labels and verifier verdicts to
   `experiments/results/feedback_disagreements.jsonl`. Each one is either a verifier bug or a label error,
   and needs a person to decide. These records are held out of training until triaged;
3. trains with the remaining labels (weight 3 versus synthetic examples) and compares the candidate with
   the deployed model before any promotion.
