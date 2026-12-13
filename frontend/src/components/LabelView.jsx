import { useEffect, useRef, useState } from "react";
import { download } from "../lib/csv.js";
import { LABELS, isDone, needsStep, nextUndone, parseBatch, progress, storageKey, toJSONL, validAnnotator } from "../lib/labels.js";

const ANNOTATOR_KEY = "hg-annotator";

function loadSaved(batch, annotator) {
  try {
    return JSON.parse(localStorage.getItem(storageKey(batch, annotator)) || "{}");
  } catch {
    return {};
  }
}

// Teachers label real tutor answers here (roadmap phase 12). Blind: no API call, no verdict shown.
export default function LabelView() {
  const [annotator, setAnnotator] = useState(() => localStorage.getItem(ANNOTATOR_KEY) || "");
  const [data, setData] = useState(null); // { items, errors, batch }
  const [labels, setLabels] = useState({});
  const [idx, setIdx] = useState(0);
  const fileRef = useRef(null);
  const codeOk = validAnnotator(annotator);
  const items = data?.items || [];
  const item = items[idx];
  const entry = item ? labels[item.id] || {} : {};

  const save = (next) => {
    setLabels(next);
    if (data) localStorage.setItem(storageKey(data.batch, annotator), JSON.stringify(next));
  };
  const update = (patch) => save({ ...labels, [item.id]: { ...entry, ...patch, ts: new Date().toISOString() } });
  const choose = (key) => update({ label: key, step: needsStep(key) ? entry.step : undefined });
  const go = (i) => setIdx(Math.max(0, Math.min(items.length - 1, i)));

  const onAnnotator = (value) => {
    setAnnotator(value);
    localStorage.setItem(ANNOTATOR_KEY, value);
    if (data) setLabels(loadSaved(data.batch, value));
  };

  const onFile = async (e) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    const parsed = parseBatch(await file.text());
    const batch = parsed.batch || file.name.replace(/\.jsonl?$/i, "");
    setData({ ...parsed, batch });
    const saved = loadSaved(batch, annotator);
    setLabels(saved);
    const first = nextUndone(parsed.items, saved, parsed.items.length - 1);
    setIdx(first < 0 ? 0 : first);
  };

  const exportLabels = () =>
    download(`labels-${data.batch}-${annotator}.jsonl`, toJSONL(items, labels, annotator) + "\n", "application/x-ndjson");

  // Keys 1-4 choose a label, arrows move; ignored while typing. Re-subscribed each render (cheap) so the
  // handler always sees the current answer.
  useEffect(() => {
    const onKey = (e) => {
      if (!item || e.metaKey || e.ctrlKey || e.altKey || /^(INPUT|TEXTAREA|SELECT|BUTTON)$/.test(e.target.tagName)) return;
      const n = Number(e.key);
      if (n >= 1 && n <= LABELS.length) choose(LABELS[n - 1].key);
      else if (e.key === "ArrowRight") go(idx + 1);
      else if (e.key === "ArrowLeft") go(idx - 1);
      else return;
      e.preventDefault();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  const prog = progress(items, labels);
  const nextOpen = items.length ? nextUndone(items, labels, idx) : -1;
  const hint = LABELS.find((l) => l.key === entry.label)?.hint;

  return (
    <div className="label-view">
      <section className="card form" aria-label="Labelling setup">
        <h2>Label tutor answers</h2>
        <p className="muted">
          For teachers building the labelled test set. Load the batch file you were sent, judge each answer yourself, and export
          your labels when you are done. The system&apos;s verdict is not shown, so your labels are independent of it. Answers and
          labels stay in this browser until you export them.
        </p>
        <div className="row-gap label-setup">
          <label className="field field-inline">
            <span className="field-label">Your annotator code</span>
            <input
              type="text"
              autoComplete="off"
              spellCheck={false}
              value={annotator}
              onChange={(e) => onAnnotator(e.target.value.trim())}
              placeholder="e.g. t1"
              aria-invalid={annotator !== "" && !codeOk}
              aria-describedby="annotator-hint"
              size={10}
            />
          </label>
          <input ref={fileRef} type="file" accept=".jsonl,.json,.txt" onChange={onFile} hidden />
          <button type="button" className="btn btn-primary" onClick={() => fileRef.current?.click()} disabled={!codeOk}>
            Load batch
          </button>
          {data && (
            <button type="button" className="btn btn-ghost" onClick={exportLabels} disabled={!prog.done}>
              Export {prog.done} label{prog.done === 1 ? "" : "s"}
            </button>
          )}
        </div>
        <p id="annotator-hint" className="field-hint">
          {annotator !== "" && !codeOk ? "Use the short code you were given (letters, digits, - or _), not your name." : "The code you were given, not your name."}
        </p>
        {data?.errors.length > 0 && (
          <p className="error small" role="alert">
            {data.errors.length} line{data.errors.length === 1 ? "" : "s"} skipped: {data.errors.slice(0, 3).join("; ")}
          </p>
        )}
      </section>

      {data && !items.length && <p className="card muted">This file has no answers to label.</p>}

      {item && (
        <section className="card label-item" aria-label={`Answer ${idx + 1} of ${items.length}`}>
          <div className="label-head">
            <span className="muted small">
              Batch {data.batch} · answer {idx + 1} of {items.length} · {prog.done} labelled
            </span>
            <progress max={prog.total} value={prog.done} aria-label="Labelled so far" />
          </div>
          <p className="label-question">{item.question}</p>
          {item.studentLevel && <p className="muted small">Student level: {item.studentLevel}</p>}

          <div className="label-choices" role="group" aria-label="Your judgement">
            {LABELS.map((l, i) => (
              <button key={l.key} type="button" className="btn" aria-pressed={entry.label === l.key} onClick={() => choose(l.key)}>
                <span className="kbd" aria-hidden="true">
                  {i + 1}
                </span>{" "}
                {l.title}
              </button>
            ))}
          </div>
          <p className="muted small label-hint" aria-live="polite">
            {hint || "Read the answer, then choose. Keys 1–4 choose, arrow keys move between answers."}
            {needsStep(entry.label) && !Number.isInteger(entry.step) && <strong> Click the first wrong step below.</strong>}
          </p>

          <ol className="label-steps">
            {item.steps.map((s, i) => (
              <li key={i}>
                <button
                  type="button"
                  className="label-step"
                  aria-pressed={needsStep(entry.label) && entry.step === i}
                  disabled={!needsStep(entry.label)}
                  onClick={() => update({ step: i })}
                >
                  <span className="label-step-n">Step {i + 1}</span>
                  <span className="mono label-step-text">{s}</span>
                </button>
              </li>
            ))}
          </ol>

          <label className="field">
            <span className="field-label">Note (optional)</span>
            <textarea rows={2} value={entry.note || ""} onChange={(e) => update({ note: e.target.value })} maxLength={2000} />
          </label>

          <div className="form-row">
            <div className="row-gap">
              <button type="button" className="btn btn-ghost" onClick={() => go(idx - 1)} disabled={idx === 0}>
                Previous
              </button>
              <button type="button" className="btn btn-ghost" onClick={() => go(idx + 1)} disabled={idx === items.length - 1}>
                Next
              </button>
            </div>
            {nextOpen >= 0 ? (
              <button type="button" className="btn btn-primary" onClick={() => setIdx(nextOpen)} disabled={!isDone(entry)}>
                Next unlabelled
              </button>
            ) : (
              <span className="pill tone-good">All {items.length} labelled: export them</span>
            )}
          </div>
        </section>
      )}
    </div>
  );
}
