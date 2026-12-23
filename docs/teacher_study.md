# Teacher-labelled real tutor answers (roadmap phase 12)

Every number this project reports so far comes from answers that were generated (HG-Bench and the
family sets) or written by LLMs for competition problems and labelled by researchers (ProcessBench). Neither
is what the system will face in a school: answers from the tutor model actually deployed, to the problems
students actually ask, judged by teachers. This study builds that test set. The tooling is complete (v1.9.0);
the labels need teachers, and none have been collected yet, so no result from this set is reported.
A stand-in labelled by two AI models is reported separately ([below](#ai-labelled-round-december-2026)).

## What it measures

The same figures as for ProcessBench, on real tutor answers: how often an error verdict is right, how many
correct answers are blocked, how many wrong ones are caught, the risk score's AUROC, whether the flagged step
is the teachers' first wrong step, and (with `streaming_eval`) how early errors are caught. It also measures
something no other set can: **how often teachers agree with each other**, which bounds how well any
checker can be judged on this kind of data.

## Workflow

```bash
# 1. Collect answers: import the tutor's logs (CSV, JSONL or JSON with question and answer columns) ...
python -m experiments.teacher import tutor_logs.csv --source "our-tutor-v3" --redact student_names.txt
#    ... or generate them with a model: Claude (paid, under the budget in experiments/llm_batch.py)
python -m experiments.teacher generate questions.jsonl --model claude-haiku-5-5 --styles quick,brief
#    ... or any model behind an OpenAI-compatible endpoint
python -m experiments.teacher generate questions.txt --model NAME --base-url URL

# 2. Make batches: every answer goes to 2 teachers (codes, not names)
python -m experiments.teacher batch --annotators t1,t2,t3 --overlap 2 --size 50

# 3. Each teacher opens the UI's "Label" tab, enters their code, loads their batch file
#    (data/teacher/batches/t1_01.jsonl ...), labels it and exports labels-t1_01-t1.jsonl.
#    Put the exported files in data/teacher/labels/.

# 4. Agreement, adjudication queue and the teacher_dev / teacher_test splits
python -m experiments.teacher build
make teacher-status

# 5. Develop on dev; score test once per release, frozen
python -m experiments.external.eval_processbench --split teacher_dev
python -m experiments.streaming_eval --split teacher_dev
python -m experiments.external.eval_processbench --split teacher_test --freeze vX.Y.Z
python -m experiments.retrain_from_feedback --teacher-dev    # the risk model may learn from dev labels only
```

Everything under `data/teacher/` is git-ignored. Only aggregates leave it: `experiments/results/teacher_agreement.json`
(annotators appear as A1, A2, ... and no text is included) and the frozen evaluation results.

## Round 1 (December 2026): what the answers are

No deployed tutor's logs are available, so round 1 is a stand-in, and results from it must say so:

- **Questions:** 150, from Pre-Algebra to Calculus, written by AI models (25 by Gemini, 125 by Claude), not asked by
  students. They were chosen to be calculation-heavy.
- **Answers:** 300, by Claude Haiku 5.5 told to reply as a tutor in a busy live chat, half in two to four short lines
  ("quick"), half in one sentence and the answer ("brief"), without checking. It is never asked to make a mistake: the
  mistakes are its own. A careful step-by-step prompt gave too few to measure (2 wrong in 50 on 25 of the questions); in
  a trial on 50 of the questions, quick answers had 7 wrong final answers in 50 and brief ones 12 in 50.
- **So the error rate is a product of the prompt**, not an estimate of how often tutors are wrong. Catch and false-block
  rates can be measured; how often a real tutor errs cannot.
- **Labels:** the teacher set takes labels from people only; the build ignores any label with an `ai-` code. The batches do not contain the correct answers; labellers get
  them on a separate sheet, worked out by code and independent of the system being tested, to save solving every
  question. They still judge every step themselves, and are told to trust their own working over the sheet.
- **First stage: 100 of the 300 answers** (files 01 and 02, a random part because the pool is shuffled before it is
  batched), each labelled by two people. At an estimated 13% wrong that is about 13 wrong answers: enough to measure
  agreement and find problems with the protocol, not enough for a precise catch rate. Files 03 to 06 are the next
  stages. The number of answers to label is decided before any result is seen, not after.

## AI-labelled round (December 2026)

Nobody had time to label the first stage, so two AI models did. This is a different measurement from the teacher
study, kept apart in `data/teacher/ai/`, in the splits `ai_dev` and `ai_test`, and in every report.

- **Who:** Claude Opus 5.6 and Claude Sonnet 5.6, each on all 100 answers of files 01 and 02. Not Haiku, which wrote
  the answers.
- **How:** each got the questions, the answers and the guide below, and worked in its own folder. They were told not to
  open the answer key, this system's verdicts or each other's labels, and their logs show they did not. They could
  calculate with Python and SymPy, which this system also uses.
- **Agreement:** the same label on 100 of 100 answers (78 correct, 20 wrong answer, 2 right answer with a wrong step) and
  the same first wrong step on all 22 errors, so nothing needed settling.
- **Check:** where code could compare the tutor's final answer with the answer key (65 of 100), every label fits it. The
  other 35, and every judgement about a step, rest on the two models alone.
- **Result, held out, scored once with v1.10.0:** of 74 answers, 6 of 18 wrong ones blocked (33%, 95% interval 13 to 58%),
  0 of 56 correct ones blocked (a true rate up to about 6% is still possible), and all 17 approved answers right. 51 of 74
  were not decided and would go to a person. v1.11.0 gives exactly the same figures.
- **What the dev answers were used for:** the question types added in v1.11.0 were chosen from the 26 dev answers. Decided
  dev answers rose from 46% to 77%, still with no wrong decision, but the held-out figure stayed at 31%: none of the 74
  held-out questions is of a new type. The dev gain is what tuning on dev looks like, not an estimate of the effect elsewhere.
- **What it does not show:** that teachers would agree. Both labellers come from the same family as the tutor and may
  share its blind spots; agreement between them is not agreement between people. Phase 12 still needs teachers.

```bash
python -m experiments.teacher build --ai                          # labels in data/teacher/ai/labels, codes ai-*
python -m experiments.external.eval_processbench --split ai_dev
```

## Design decisions

- **Blind labels.** The Label tab never calls the API and never shows the system's verdict or risk, and each
  teacher gets their own batch file. Labels given while looking at the system's verdict (the "Was this
  right?" buttons) are anchored to it: they feed `make retrain`, never this test set.
- **Two teachers per answer.** Agreement is reported as Krippendorff's alpha (any number of teachers,
  missing labels allowed) for wrong-vs-right and for the three-way label, Cohen's kappa per pair of
  teachers, and the share of pairs that chose the same first wrong step. Krippendorff's guideline: alpha
  of 0.8 or more is reliable, 0.667 to 0.8 supports only tentative conclusions. Raw agreement is also
  given but overstates reliability when most answers are correct.
- **Gold labels.** An answer is gold when its labels agree on the label and the first wrong step (both
  teachers; a strict majority when three or more labelled it). `unsure` is not a vote. Everything else
  goes to `data/teacher/adjudication_queue.jsonl` with all labels and notes; a third teacher's or a
  discussion's decision, saved as a label file in `data/teacher/adjudicated/`, settles it.
- **Split by problem.** 30% of problems go to dev and 70% to test, by a salted hash of the normalized
  question. An answer never changes split as labels arrive, and two answers to the same problem are always
  on the same side.
- **A growing test set.** The test split grows as batches are labelled. Every evaluation records a hash of
  the split file (`data_sha256`), so a frozen result says exactly which version it scored; compare
  releases only on the same version.
- **Steps.** An answer's steps are its paragraphs if it has blank lines, otherwise its lines. They are
  fixed when the answer enters the pool, so "step 3" means the same text to every teacher and to the
  evaluator.

## How many answers

The 95% confidence interval of a rate measured on n answers (Wilson interval, half-width in percentage
points):

| n | rate 50% | rate 80% | rate 90% |
|---|---|---|---|
| 25 | ±18.2 | ±15.1 | ±12.2 |
| 50 | ±13.4 | ±10.9 | ±8.5 |
| 100 | ±9.6 | ±7.8 | ±6.0 |
| 200 | ±6.9 | ±5.5 | ±4.2 |
| 400 | ±4.9 | ±3.9 | ±3.0 |

Rates are measured on subsets: the catch rate on wrong answers only, the false-block rate on correct ones
only. If 25% of a deployed tutor's answers are wrong, a test split of 280 answers (400 labelled, 70% in test)
holds about 70 wrong ones, and a catch rate near 50% is known to about ±11 points. A first round of 300 to 400
answers with two teachers each (600 to 800 labels, about 20 to 30 hours of teacher time at 2 minutes a label)
gives usable figures; a few thousand are needed to compare topics.

## Privacy and consent

- Tutor answers can quote students. Remove names before import (`--redact` takes a list); email addresses,
  phone numbers and links are removed automatically. Do not import student work, only tutor answers.
- Teachers are identified by codes. The agreement report replaces even the codes with A1, A2, ...
- Teachers should know what their labels are for and that they can withdraw them (delete their files from
  `data/teacher/labels/` and rebuild). If the answers come from a school's deployment, follow its data
  agreement; research use may need ethics approval.

## Guide for teachers

You will see a math question and a tutor's answer split into numbered steps. Judge the answer as you would
a student's worked solution, then choose one label:

| Label | When | First wrong step |
|---|---|---|
| **Correct** | Every step and the final answer are right | — |
| **Wrong answer** | The final answer is wrong (or missing, or answers a different question) | The first step that is wrong |
| **Right answer, wrong step** | The final answer is right but a step is wrong: a calculation, a rule misapplied, a root lost then found, a claim that does not follow | The first step that is wrong |
| **Not sure** | You cannot tell, or the question itself is unclear | — |

- **The first wrong step** is the earliest step that a careful teacher would mark wrong, even if later steps
  fix it. A step that only copies an earlier mistake is not the first.
- **Not wrong:** a different but valid method, skipped routine algebra, an unsimplified but equal answer
  (`2/4` for `1/2`), a different but equivalent notation (`x ∈ (2, ∞)` for `x > 2`), a value substituted
  only to be rejected.
- **Wrong:** a correct-looking step that does not follow from the one before, a sign or arithmetic slip,
  a missing solution (`x = 3` when `x = ±3`), an extra solution not rejected, wrong units, a missing `+ C`
  on an indefinite integral.
- Judge the mathematics, not the style. Explanations that are clumsy but correct are correct.
- Use **Not sure** rather than guess; a note saying why helps adjudication.
- Keys: 1–4 choose a label, ← → move between answers. Your work is saved in the browser as you go; export
  when you finish a batch (you can export a partial batch and continue later).
