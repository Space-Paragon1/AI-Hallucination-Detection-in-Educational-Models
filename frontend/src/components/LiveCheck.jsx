import { useEffect, useRef, useState } from "react";
import { scorePartial } from "../api/client.js";
import { STEP_STATUS } from "../lib/format.js";
import { SPEEDS, advance, alertState, lastBoundary, progressText } from "../lib/stream.js";
import { VerdictBanner } from "./ResultView.jsx";

const FINAL_SENT = -1;

// Replays the answer as if the tutor model were writing it, and checks each step as soon as it is complete.
// The parent gives it a `key` per question and answer, so a new input starts from a fresh state.
export default function LiveCheck({ input, onOpenFull }) {
  const answer = input.modelAnswer;
  const [n, setN] = useState(0); // characters written so far
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState("normal");
  const [stopOnError, setStopOnError] = useState(true);
  const [progress, setProgress] = useState(null);
  const [final, setFinal] = useState(null);
  const [stopped, setStopped] = useState(null); // { alert, checked }
  const [error, setError] = useState(null);
  // Read by the timer callback, which must not depend on render state.
  const nRef = useRef(0);
  const speedRef = useRef("normal");
  const stopRef = useRef(true);
  const busy = useRef(false);
  const sent = useRef(0); // the boundary last sent, or FINAL_SENT
  const ctl = useRef(new AbortController());

  const written = answer.slice(0, n);
  const finished = answer.length > 0 && n >= answer.length;

  // A fresh controller per mount (React's development mode mounts twice and the first unmount aborts).
  useEffect(() => {
    ctl.current = new AbortController();
    busy.current = false;
    return () => ctl.current.abort();
  }, []);

  const reset = () => {
    ctl.current.abort();
    ctl.current = new AbortController();
    nRef.current = 0;
    sent.current = 0;
    busy.current = false;
    setN(0);
    setPlaying(false);
    setProgress(null);
    setFinal(null);
    setStopped(null);
    setError(null);
  };

  // One request at a time: whenever a new step boundary has been written, and once with the whole answer.
  const maybeCheck = (k) => {
    if (busy.current || sent.current === FINAL_SENT) return;
    const text = answer.slice(0, k);
    const done = k >= answer.length;
    const boundary = lastBoundary(text);
    if (!done && boundary <= sent.current) return;
    sent.current = done ? FINAL_SENT : boundary;
    busy.current = true;
    const signal = ctl.current.signal;
    scorePartial(
      { question: input.question, partialAnswer: done ? answer : text.slice(0, boundary), studentLevel: input.studentLevel, done },
      signal,
    )
      .then((res) => {
        setProgress(res);
        if (res.done) {
          setFinal(res.score);
          setPlaying(false);
        } else if (stopRef.current && res.recommendation === "stop") {
          setPlaying(false);
          setStopped({ alert: alertState(res).confirmed, checked: res.checked_chars });
        }
      })
      .catch((e) => {
        if (e.name === "AbortError") return;
        setError(e.message);
        setPlaying(false);
      })
      .finally(() => {
        if (!signal.aborted) busy.current = false;
      });
  };

  // Typing: the timer keeps running after the last character until the final result has arrived.
  useEffect(() => {
    if (!playing) return undefined;
    const id = setInterval(() => {
      const k = advance(nRef.current, answer.length, speedRef.current);
      nRef.current = k;
      setN(k);
      maybeCheck(k);
    }, 40);
    return () => clearInterval(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [playing]);

  const play = () => {
    if (playing) return setPlaying(false);
    if (finished || stopped || error) reset();
    setPlaying(true);
  };
  const keepWriting = () => {
    stopRef.current = false;
    setStopOnError(false);
    setStopped(null);
    setPlaying(true);
  };
  const chooseSpeed = (s) => {
    speedRef.current = s;
    setSpeed(s);
  };
  const toggleStop = (on) => {
    stopRef.current = on;
    setStopOnError(on);
  };

  const checked = Math.min(progress?.checked_chars || 0, written.length);
  const { provisional } = alertState(progress);
  const alertsByStep = new Map((progress?.alerts || []).map((a) => [a.step, a]));
  const canPlay = input.question.trim() && answer.trim();
  const label = playing && !finished ? "Pause" : n > 0 && !finished && !stopped && !error ? "Resume" : "Play";

  return (
    <section className="card live" aria-labelledby="live-h">
      <h2 id="live-h">Live check</h2>
      <p className="muted small">
        The answer above is replayed as if the tutor model were writing it. Each step is checked as soon as it is complete. A wrong step
        that the next step does not withdraw stops the tutor before the student sees anything. Integrations use{" "}
        <code>POST /v1/score/partial</code> or the <code>/v1/stream</code> WebSocket.
      </p>

      <div className="form-row live-controls">
        <button type="button" className="btn btn-primary" onClick={play} disabled={!canPlay}>
          {label}
        </button>
        <button type="button" className="btn btn-ghost" onClick={reset} disabled={n === 0}>
          Reset
        </button>
        <div className="segmented" role="group" aria-label="Writing speed">
          {Object.keys(SPEEDS).map((s) => (
            <button key={s} type="button" className="btn btn-ghost small" aria-pressed={speed === s} onClick={() => chooseSpeed(s)}>
              {s[0].toUpperCase() + s.slice(1)}
            </button>
          ))}
        </div>
        <label className="live-toggle small">
          <input type="checkbox" checked={stopOnError} onChange={(e) => toggleStop(e.target.checked)} />
          Stop the tutor at a confirmed error
        </label>
      </div>

      <pre className="live-text mono" aria-label="The tutor's answer so far">
        <span className="live-checked">{written.slice(0, checked)}</span>
        {written.slice(checked)}
        {playing && !finished && <span className="live-caret" aria-hidden="true" />}
      </pre>
      <p className="muted small" role="status">
        {progressText(progress, written.length)}
      </p>

      {error && (
        <p className="card error" role="alert">
          {error}
        </p>
      )}
      {stopped && (
        <div className="verdict tone-critical" role="alert">
          <span className="verdict-icon" aria-hidden="true">
            ✕
          </span>
          <div>
            <p className="verdict-title">
              Stopped after {Math.round((100 * stopped.checked) / answer.length)}% of the answer: step {stopped.alert.step + 1} is wrong
            </p>
            <p className="verdict-guidance">
              {stopped.alert.message} In a tutoring system the answer would be regenerated here, before the student sees it.
            </p>
            <button type="button" className="btn btn-ghost small" onClick={keepWriting}>
              Keep writing anyway
            </button>
          </div>
        </div>
      )}
      {!stopped && !final && provisional && (
        <p className="step-note note-warn">
          Possible error in step {provisional.step + 1}: {provisional.message} Waiting for the next step before stopping.
        </p>
      )}
      {final && (
        <div className="live-final">
          <VerdictBanner result={final} />
          <button type="button" className="btn btn-ghost small" onClick={onOpenFull}>
            Open the full result
          </button>
        </div>
      )}

      {progress?.steps?.length > 0 && (
        <ol className="steps">
          {progress.steps.map((s) => (
            <li key={s.index} className={`step step-${s.status}`}>
              <span className="step-status" title={STEP_STATUS[s.status].label}>
                <span aria-hidden="true">{STEP_STATUS[s.status].icon}</span>
                <span className="sr-only">{STEP_STATUS[s.status].label}</span>
              </span>
              <div className="step-body">
                <code className="step-text">{s.text}</code>
                {alertsByStep.has(s.index) && (
                  <p className={`step-note note-${alertsByStep.get(s.index).confirmed ? "fail" : "warn"}`}>
                    {alertsByStep.get(s.index).confirmed ? "" : "Possibly wrong: "}
                    {alertsByStep.get(s.index).message}
                  </p>
                )}
              </div>
            </li>
          ))}
        </ol>
      )}
    </section>
  );
}
