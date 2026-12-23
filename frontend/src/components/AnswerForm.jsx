import { useState } from "react";
import { EXAMPLES } from "../lib/examples.js";
import { Field, LinkButton, Row } from "./ui.jsx";

const rowsFor = (text, min, max) => Math.min(max, Math.max(min, text.split("\n").length));

/** The question, the tutor's answer and the level. Used by Check one answer, and by Live check to change what it plays. */
export default function AnswerForm({ value, onChange, onSubmit, busy = false, submitLabel = "Check answer", levels, limits, onExample }) {
  const [tried, setTried] = useState(false);
  const set = (key) => (e) => onChange({ ...value, [key]: e.target.value });
  const noQuestion = !value.question.trim();
  const noAnswer = !value.modelAnswer.trim();

  const submit = (e) => {
    e.preventDefault();
    if (busy) return;
    setTried(true);
    if (!noQuestion && !noAnswer) onSubmit();
  };
  const onKeyDown = (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") submit(e);
  };

  return (
    <form className="contents" onSubmit={submit} onKeyDown={onKeyDown} noValidate aria-label="Answer to check">
      <Row
        className="fill"
        page={
          <div className="fields">
            <Field
              as="textarea"
              maths
              label="Question"
              rows={rowsFor(value.question, 1, 4)}
              value={value.question}
              onChange={set("question")}
              maxLength={limits?.max_question_chars}
              placeholder="Solve for x: 2x + 6 = 14"
              error={tried && noQuestion && "Enter the question the tutor was answering."}
            />
            <Field
              as="textarea"
              maths
              label="Tutor's answer"
              hint="One step per line"
              rows={rowsFor(value.modelAnswer, 6, 16)}
              value={value.modelAnswer}
              onChange={set("modelAnswer")}
              maxLength={limits?.max_answer_chars}
              error={tried && noAnswer && "Paste the tutor's answer. A final answer alone is enough."}
            />
            <div className="submit">
              <Field as="select" label="Student level" hint="Optional" value={value.studentLevel} onChange={set("studentLevel")}>
                <option value="">Not set</option>
                {levels.map((l) => (
                  <option key={l} value={l}>
                    {l}
                  </option>
                ))}
              </Field>
              <button type="submit" className="hg-btn primary" aria-disabled={busy || undefined}>
                {busy ? "Checking" : submitLabel}
              </button>
              <span className="hg-label hg-hide-s">Cmd or Ctrl + Enter</span>
            </div>
          </div>
        }
        margin={
          <>
            <h2>Try an example</h2>
            <ul className="examples">
              {EXAMPLES.map((ex) => (
                <li key={ex.name}>
                  <LinkButton onClick={() => onExample({ question: ex.question, modelAnswer: ex.answer, studentLevel: ex.level })}>{ex.name}</LinkButton>
                </li>
              ))}
            </ul>
          </>
        }
      />
    </form>
  );
}
