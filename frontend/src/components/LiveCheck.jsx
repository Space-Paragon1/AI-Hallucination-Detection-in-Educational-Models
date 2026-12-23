import { useEffect, useRef, useState } from "react";
import { scorePartial } from "../api/client.js";
import { draftSteps, headline, outcomeOf, sizeFor, stepRows } from "../lib/check.js";
import { VERDICTS } from "../lib/format.js";
import { splitStep } from "../lib/maths.js";
import { SPEEDS, TICK_MS, advance, alertState, lastBoundary, nextBoundary, typingParts } from "../lib/stream.js";
import { Blank, Button, LinkButton, Maths, Message, OfflineNotice, QuestionRow, Row, Segmented, Step, Switch, Verdict, Work } from "./ui.jsx";

const FINAL_SENT = -1;
const HOLD_MS = 1200; // a pause on a possible error, long enough to read it
const calm = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

function rowsFor(progress, final) {
  if (!progress) return [];
  const alerts = progress.alerts || [];
  const rows = stepRows({ steps: progress.steps, checks: alerts.map((a) => ({ step: a.step, status: "fail", message: a.message })) });
  return rows.map((row) => {
    if (row.status !== "failed") return { ...row, label: `Step ${row.n}` };
    const confirmed = final || alerts.some((a) => a.step === row.n - 1 && a.confirmed);
    return confirmed
      ? { ...row, label: `Step ${row.n}`, word: "Failed: confirmed", detail: "" }
      : { ...row, label: `Step ${row.n}`, status: "possible", word: "Possible error", detail: "Provisional. The next step will confirm it or clear it." };
  });
}

// Replays the answer as if the tutor were writing it, and checks each step as soon as it is complete.
// The parent gives it a `key` per question and answer, so a new input starts from a fresh state.
export default function LiveCheck({ input, onOpenFull, onChangeAnswer }) {
  const answer = input.modelAnswer.trim();
  const [n, setN] = useState(0); // characters written so far
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [stopOnError, setStopOnError] = useState(true);
  const [progress, setProgress] = useState(null);
  const [final, setFinal] = useState(null);
  const [stopped, setStopped] = useState(null); // the confirmed alert that stopped the tutor
  const [error, setError] = useState(null);
  // Read by the timer callback, which must not depend on render state.
  const at = useRef(0);
  const speedRef = useRef(1);
  const stopRef = useRef(true);
  const busy = useRef(false);
  const sent = useRef(0); // the boundary last sent, or FINAL_SENT
  const held = useRef({ until: 0, step: -1 });
  const ctl = useRef(new AbortController());

  // A fresh controller per mount (React's development mode mounts twice and the first unmount aborts).
  useEffect(() => {
    ctl.current = new AbortController();
    busy.current = false;
    return () => ctl.current.abort();
  }, []);

  const reset = () => {
    ctl.current.abort();
    ctl.current = new AbortController();
    at.current = 0;
    sent.current = 0;
    busy.current = false;
    held.current = { until: 0, step: -1 };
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
    const { signal } = ctl.current;
    scorePartial({ question: input.question, partialAnswer: done ? answer : text.slice(0, boundary), studentLevel: input.studentLevel, done }, signal)
      .then((res) => {
        setProgress(res);
        const { confirmed, provisional } = alertState(res);
        if (res.done) {
          setFinal(res.score);
          setPlaying(false);
        } else if (stopRef.current && res.recommendation === "stop") {
          setPlaying(false);
          setStopped(confirmed);
        } else if (provisional && provisional.step !== held.current.step) {
          held.current = { until: Date.now() + HOLD_MS / speedRef.current, step: provisional.step };
        }
      })
      .catch((e) => {
        if (e.name === "AbortError") return;
        setError(e);
        setPlaying(false);
      })
      .finally(() => {
        if (!signal.aborted) busy.current = false;
      });
  };

  // The timer keeps running after the last character until the final result has arrived. With reduced
  // motion the answer appears a step at a time instead of being typed.
  useEffect(() => {
    if (!playing) return undefined;
    const still = calm();
    const id = setInterval(
      () => {
        if (Date.now() < held.current.until) return;
        at.current = still ? nextBoundary(answer, at.current) : advance(at.current, answer.length, speedRef.current);
        const k = Math.floor(at.current);
        setN(k);
        maybeCheck(k);
      },
      still ? HOLD_MS / speedRef.current : TICK_MS,
    );
    return () => clearInterval(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [playing]);

  const over = Boolean(final || stopped || error);
  const play = () => {
    if (playing) return setPlaying(false);
    if (over) reset();
    setPlaying(true);
  };
  const setStop = (on) => {
    stopRef.current = on;
    setStopOnError(on);
  };
  const keepGoing = () => {
    setStop(false);
    setStopped(null);
    setPlaying(true);
  };

  const size = sizeFor(draftSteps(answer).map((s) => ({ parts: splitStep(s) })));
  const rows = rowsFor(progress, final);
  const typing = !over && n > 0 ? answer.slice(progress?.checked_chars || 0, n) : "";
  const writing = typing.trim() !== "";
  const shown = Math.round((100 * n) / answer.length);
  const { confirmed, provisional } = alertState(progress);

  const headFor = () => {
    if (final) return headline(final, VERDICTS);
    if (stopped) return { title: `Stopped after ${shown}% of the answer: step ${stopped.step + 1} is wrong`, detail: "The student never sees the rest of the answer." };
    if (error) return { title: "The check was interrupted", detail: "Not every step written so far has been checked." };
    if (confirmed) return { title: `Step ${confirmed.step + 1} is wrong`, detail: "Confirmed. The tutor keeps going because stopping is switched off." };
    if (provisional) return { title: "Possible error", detail: `Step ${provisional.step + 1} does not hold up. Waiting for the next step to confirm it.` };
    if (n > 0) return { title: "The tutor is writing", detail: "Each step is checked as soon as it is finished." };
    return { title: "Check while it types", detail: "Play the tutor's answer as if it were being typed. Each step is checked as soon as it is finished." };
  };
  const head = headFor();
  if (final && outcomeOf(final) === "block") {
    head.guidance = "";
    head.detail = stopOnError
      ? "The error was only confirmed by the last step, so the whole answer had been written."
      : "The tutor was not stopped, so the whole answer was shown.";
  }
  const outcome = final ? outcomeOf(final) : stopped || confirmed ? "block" : null;

  return (
    <>
      {error?.offline && <OfflineNotice onRetry={play}>The replay stopped here.</OfflineNotice>}
      <Row
        as="section"
        className="first top live"
        aria-label="Status"
        page={
          <div aria-live="assertive">
            <Verdict outcome={outcome} icon={outcome || (provisional ? "possible" : null)} title={head.title}>
              {head.guidance && <strong>{head.guidance}</strong>} <Maths src={head.detail} />
            </Verdict>
            {error && !error.offline && <Message>{error.message}</Message>}
          </div>
        }
        margin={
          <>
            <div className="hg-label">Shown to the student</div>
            <div className="hg-pct">{shown}%</div>
            <div className="hg-track spaced">
              <i style={{ width: `${shown}%` }} />
              {stopped && <i className="stop" style={{ left: `${shown}%` }} />}
            </div>
            <p className="hg-label spaced">
              {stopped ? `The last ${100 - shown}% was held back.` : shown === 100 ? "The whole answer was shown." : n > 0 ? "Everything written so far." : "Nothing yet."}
            </p>
          </>
        }
      />
      <QuestionRow question={input.question}>
        {(stopped || final) && <LinkButton onClick={onOpenFull}>See the full check</LinkButton>}
        {stopped && <LinkButton onClick={keepGoing}>Let the tutor finish</LinkButton>}
        {n === 0 && <LinkButton onClick={onChangeAnswer}>Use another answer</LinkButton>}
      </QuestionRow>
      <ol aria-label="The tutor's answer, as it is typed">
        {rows.map((row) => (
          <Step key={row.n} row={row} size={size} className={row.status === "failed" && playing ? "snap" : row.status === "failed" && stopped ? "snap" : ""} />
        ))}
        {writing && (
          <Row
            as="li"
            middle
            className="unborn"
            page={
              <div className="hg-line">
                <div className="n">Step {rows.length + 1}</div>
                <div className="b">
                  <Work parts={typingParts(typing)} size={size} caret={playing} />
                </div>
              </div>
            }
          />
        )}
        {stopped && shown < 100 && (
          <Step className="never" row={{ label: `Step ${rows.length + 1}`, parts: { note: "Held back from the student" }, status: "stopped", word: "Stopped before this step" }} />
        )}
        {n === 0 && (
          <Row as="li" className="unborn ghost" page={<div className="hg-line"><div className="n">Step 1</div></div>} />
        )}
      </ol>
      <Blank ruled={false} />
      <Row
        as="section"
        className="foot"
        aria-label="Playback"
        page={
          <div className="hg-bar">
            <Button primary className="play" onClick={play}>
              {playing ? "Pause" : over ? "Play again" : n > 0 ? "Resume" : "Play"}
            </Button>
            <Button onClick={reset} disabled={n === 0}>
              Reset
            </Button>
            <div className="speed">
              <span className="hg-label">Speed</span>
              <Segmented
                label="Speed"
                options={SPEEDS.map((s) => [s, `${s}×`])}
                value={speed}
                onChange={(s) => {
                  speedRef.current = s;
                  setSpeed(s);
                }}
              />
            </div>
          </div>
        }
        margin={
          <Switch checked={stopOnError} onChange={setStop}>
            <strong>Stop the tutor at a confirmed error</strong>
          </Switch>
        }
      />
    </>
  );
}
