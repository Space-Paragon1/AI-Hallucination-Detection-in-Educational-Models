import { EXAMPLES } from "../lib/examples.js";

export default function AnswerForm({ value, onChange, onSubmit, loading, levels, limits }) {
  const set = (key) => (e) => onChange({ ...value, [key]: e.target.value });
  const canSubmit = value.question.trim() && value.modelAnswer.trim() && !loading;

  const submit = (e) => {
    e.preventDefault();
    if (canSubmit && onSubmit) onSubmit();
  };
  const onKeyDown = (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") submit(e);
  };

  return (
    <form className="card form" onSubmit={submit} onKeyDown={onKeyDown} aria-label="Answer to check">
      <div className="examples" role="group" aria-label="Load an example">
        <span className="examples-label">Examples</span>
        {EXAMPLES.map((ex) => (
          <button
            key={ex.name}
            type="button"
            className={`chip chip-${ex.tag}`}
            onClick={() => onChange({ question: ex.question, modelAnswer: ex.answer, studentLevel: ex.level })}
          >
            {ex.name}
          </button>
        ))}
      </div>

      <label className="field">
        <span className="field-label">Question</span>
        <textarea
          rows={2}
          value={value.question}
          onChange={set("question")}
          maxLength={limits?.max_question_chars}
          placeholder="Solve for x: 2x + 3 = 11"
          required
        />
      </label>

      <label className="field">
        <span className="field-label">Tutor model's answer</span>
        <textarea
          rows={7}
          value={value.modelAnswer}
          onChange={set("modelAnswer")}
          maxLength={limits?.max_answer_chars}
          placeholder={"Subtract 3 from both sides: 2x = 8.\nDivide by 2: x = 4."}
          required
          className="mono"
        />
        <span className="field-hint">Plain text, Markdown or LaTeX. Steps can be on separate lines or joined with →.</span>
      </label>

      <div className="form-row">
        <label className="field field-inline">
          <span className="field-label">Student level</span>
          <select value={value.studentLevel} onChange={set("studentLevel")}>
            <option value="">Not specified</option>
            {levels.map((l) => (
              <option key={l} value={l}>
                {l}
              </option>
            ))}
          </select>
        </label>
        {onSubmit && (
          <button type="submit" className="btn btn-primary" disabled={!canSubmit}>
            {loading ? "Checking…" : "Check answer"}
            {!loading && <kbd aria-hidden="true">⌘↵</kbd>}
          </button>
        )}
      </div>
    </form>
  );
}
