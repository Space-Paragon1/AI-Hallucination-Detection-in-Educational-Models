# Model card: Hallucination Guard risk model v1.10.1

Format after Mitchell et al., *Model Cards for Model Reporting*. The deployed artifact is
`backend/models/risk_model.json`; its `version`, `training` and `metrics` fields are written by
`experiments/train.py` and served at `GET /v1/meta`.

## Model details

- **What it is**: L2-regularized logistic regression (C = 0.5) over 21 features, followed by isotonic
  calibration (16 knots), stored as JSON and evaluated with NumPy. No pickles, and no scikit-learn at
  runtime.
- **What it outputs**: P(the tutor answer is hallucinated), meaning a wrong final result *or* an invalid
  step. In the service this probability is then **clipped to the bounds implied by the symbolic
  verdict** (`backend/app/core/scoring.py`), so the model can never overrule a proof.
- **Inputs**: 12 verifier features (final answer verified, contradicted or inconclusive; number of failing
  steps and arithmetic errors; share of steps verified; whether the problem type is supported; whether
  a claim was found; missing `+ C`; approximate claim) and 9 text features (hedges, overconfident words,
  self-correction, mentions of checking, a final-answer marker, step count, length, number of
  equations, share of numbers not in the question).
- **Explainability**: each response includes the per-feature logit contributions
  `coef × (x − mean) / scale`, which the UI shows as "What moved the risk".
- **Alternatives considered**: gradient boosting and random forests (see [results.md](results.md),
  "Model selection"). They match logistic regression when evidence is available and gain about 0.05 AUROC
  when it is masked, still near chance. Logistic regression was kept for portability and exact
  explanations.
- **Review section (since v1.4.0)**: a second logistic regression (C = 0.3) on the same 21 features, stored
  in the same file under `review`, scores only answers the verifiers leave `unverified`. Its probability
  `p` (Platt-calibrated) sets the risk to `0.50 + 0.09 p`, inside the review band, so it orders the review
  queue and never changes the action. Largest weights: answer length (+), a stated final answer (−),
  relations the verifiers checked (−), equations written (−), emphatic words (+), self-corrections (+).

## Intended use

- **Primary**: a gate in AI tutoring systems that decides whether a math answer is shown as is, shown
  with a prompt to check, or withheld and regenerated, with thresholds by student level.
- **Secondary**: offline auditing of tutor-model outputs (batch API, CSV export) and collecting teacher
  labels.
- **Out of scope**: grading student work, any high-stakes decision about a student, non-math content,
  and math outside the verified problem types (word problems unless translation is
  switched on, geometry, proofs other than a chain of
  equalities, counting with conditions), where the output is `unverified` with risk in [0.50, 0.59]
  (always reviewed).

## Training data

HG-Bench `train` (2,498 answers, 630 problems; [datasheet](dataset.md)), duplicated with verifier
evidence masked ("verifier dropout", 4,996 rows), so that behaviour without evidence is learned rather
than extrapolated. Calibration uses HG-Bench `dev` (original + masked). Neither `test` split, nor
`test_ood`, nor the challenge set, is used for training or calibration.

The review section is trained on real LLM solutions: the 849 ProcessBench *dev* solutions (727 problems,
63% with an error) that the verifiers leave unverified. Platt scaling is fitted on 5×5-fold out-of-fold
predictions grouped by problem. ProcessBench *test* is never used for training.

## Evaluation

Frozen first evaluation of the held-out data. The full deployed system is the model plus evidence bounds;
95% cluster-bootstrap CIs are over problems.

| Split | AUROC | Hallucinations blocked | Correct answers blocked | Correct answers flagged for review | ECE |
|---|---|---|---|---|---|
| Test (n = 830) | 1.000 [1.000, 1.000] | 99.8% [99.3, 100] | 0.0% [0, 0] | 0.2% | 0.010 |
| Test-OOD (n = 1,405) | 0.999 [0.997, 1.000] | 99.9% [99.4, 100] | 0.0% [0, 0] | 0.0% | 0.009 |
| Challenge (n = 72) | 0.986 [0.957, 0.998] | 81.8% [67.7, 93.8] | 0.0% [0, 0] | 15.4% | 0.010 |

**Real LLM solutions.** On 2,439 held-out ProcessBench solutions (competition math, expert labels), the
v1.10.1 system with word-problem translation off (identical to v1.7.0, which caught one more wrong solution than v1.5.0 and v1.6.0; the rounded figures are unchanged) has error verdicts that are right 87.0% of the time, 3.0% of correct solutions are blocked, and three
wrong solutions are labelled `correct` (most likely a right final number after a wrong step; 0 in v1.1.0 and
v1.2.0, 1 in v1.3.0 and v1.4.0). It decides only 10.5% of solutions. The risk's AUROC there was 0.57 up to
v1.3.0, because the synthetic-data model barely ranks answers the verifiers could not check; with the review
section it is **0.757** [0.737, 0.778] (grouped cross-validation on dev had predicted 0.80). This is why the risk of an
`unverified` answer is confined to [0.50, 0.59] since v1.1.0. In v1.0.0 the model extrapolated to about
0.8 and blocked 54% of correct solutions. Details are in [results.md](results.md).

With verifier evidence masked, the model's AUROC on dev is 0.52: on its own the text carries almost no
signal (by design of the benchmark). Nearly all of the detection comes from the verifiers. The model's
job is calibration, plus a sensible fallback when no evidence is available.

## Ethical considerations and risks

- **False reassurance** is the costliest failure: an `allow` on a wrong answer teaches a student
  something false. Evidence bounds cap the risk of a fully verified answer at 0.25, and every *correct*
  verdict comes from re-solving the problem, not from the model. Unverifiable answers are never allowed
  automatically and never blocked: their risk is held in [0.50, 0.59], above every level's review
  threshold and below every block threshold (a tested guarantee).
- **False alarms** cost trust and teacher time. No correct answer in any held-out split was blocked, but
  out-of-scope correct answers are sent to review (15% of correct challenge answers).
- **Distribution shift**: the training data is synthetic. Expect lower recall on unusual phrasing.
  Extraction failures degrade to `unverified` (review), not to `correct`.
- **Feedback loop**: `make retrain` excludes labels that disagree with the verifiers until a person
  triages them, so a mislabelled example cannot silently move the model away from a proof.

## Caveats

The benchmark's error types were designed by the same developers who wrote the verifiers. The challenge
set is small and was also written by the developers. ProcessBench is real model output but competition
math rather than tutoring, and the model was not trained on it. Before relying on these numbers in a deployment,
collect teacher-labelled answers from the tutor model actually in use: `python -m experiments.teacher` and the
UI's Label tab implement the protocol in [teacher_study.md](teacher_study.md); no such labels exist yet. A small stand-in labelled by two AI models, not by
people, is described there (74 held-out answers: 6 of 18 wrong blocked, 0 of 56 correct blocked).
