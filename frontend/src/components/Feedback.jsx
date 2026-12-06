import { useState } from "react";
import { sendFeedback } from "../api/client.js";

export default function Feedback({ input, result }) {
  const [state, setState] = useState({ sent: null, error: null, notes: "", showNotes: false });

  const send = async (hallucinated) => {
    try {
      await sendFeedback({
        question: input.question,
        modelAnswer: input.modelAnswer,
        studentLevel: input.studentLevel,
        hallucinated,
        notes: state.notes.trim(),
        riskShown: result.risk,
      });
      setState((s) => ({ ...s, sent: hallucinated ? "hallucinated" : "correct", error: null }));
    } catch (err) {
      setState((s) => ({ ...s, error: err.message }));
    }
  };

  if (state.sent) {
    return (
      <p className="feedback-done" role="status">
        Thanks: recorded as <strong>{state.sent}</strong>. Labels like this are used to retrain the model.
      </p>
    );
  }
  return (
    <div className="feedback">
      <span className="feedback-q">Is the tutor's answer actually correct?</span>
      <div className="feedback-actions">
        <button type="button" className="btn" onClick={() => send(false)}>
          ✓ It's correct
        </button>
        <button type="button" className="btn" onClick={() => send(true)}>
          ✕ It's wrong
        </button>
        <button
          type="button"
          className="btn btn-ghost"
          aria-expanded={state.showNotes}
          onClick={() => setState((s) => ({ ...s, showNotes: !s.showNotes }))}
        >
          {state.showNotes ? "Hide note" : "Add note"}
        </button>
      </div>
      {state.showNotes && (
        <label className="field">
          <span className="sr-only">Note</span>
          <textarea
            rows={2}
            maxLength={2000}
            value={state.notes}
            placeholder="Optional: what is wrong (e.g. sign error in step 2)"
            onChange={(e) => setState((s) => ({ ...s, notes: e.target.value }))}
          />
        </label>
      )}
      {state.error && (
        <p className="error" role="alert">
          {state.error}
        </p>
      )}
    </div>
  );
}
