import { useState } from "react";
import { sendFeedback } from "../api/client.js";
import { Button, Field, LinkButton, Message } from "./ui.jsx";

/** One record per check: a choice is sent at once, or with the note when the note is open. */
export default function Feedback({ input, result }) {
  const [choice, setChoice] = useState(null); // null, "right" or "wrong"
  const [sent, setSent] = useState(false);
  const [noteOpen, setNoteOpen] = useState(false);
  const [note, setNote] = useState("");
  const [error, setError] = useState(null);

  const send = async (value) => {
    setError(null);
    try {
      await sendFeedback({
        question: input.question,
        modelAnswer: input.modelAnswer,
        studentLevel: input.studentLevel,
        hallucinated: value === "wrong",
        notes: note.trim(),
        riskShown: result.risk,
      });
      setSent(true);
      setNoteOpen(false);
    } catch (err) {
      setError(err.message);
    }
  };
  const choose = (value) => {
    if (sent) return;
    setChoice(value);
    if (!noteOpen) send(value);
  };

  return (
    <>
      <h2>Is the tutor's answer actually correct?</h2>
      <div className="hg-bar tight answers">
        <Button aria-pressed={choice === "right"} aria-disabled={sent || undefined} onClick={() => choose("right")}>
          It's correct
        </Button>
        <Button aria-pressed={choice === "wrong"} aria-disabled={sent || undefined} onClick={() => choose("wrong")}>
          It's wrong
        </Button>
        {!sent && (
          <LinkButton aria-expanded={noteOpen} onClick={() => setNoteOpen(!noteOpen)}>
            {noteOpen ? "Remove note" : "Add note"}
          </LinkButton>
        )}
      </div>
      {noteOpen && (
        <div className="note">
          <Field as="textarea" label="Note" rows={2} maxLength={2000} value={note} onChange={(e) => setNote(e.target.value)} />
          <Button disabled={!choice} onClick={() => send(choice)}>
            Save with note
          </Button>
        </div>
      )}
      <p aria-live="polite" className="hg-label thanks">
        {sent ? "Thanks. Your answer is saved with this check." : noteOpen && !choice ? "Choose correct or wrong, then save." : ""}
      </p>
      {error && <Message>{error}</Message>}
    </>
  );
}
