import { useEffect, useState } from "react";
import { download } from "../lib/csv.js";
import { LABELS, isDone, needsStep, nextUndone, parseBatch, progress, storageKey, toJSONL, validAnnotator } from "../lib/labels.js";
import { splitStep } from "../lib/maths.js";
import { plural } from "../lib/words.js";
import { Button, Field, FileButton, LinkButton, Maths, Message, Row, Work } from "./ui.jsx";

const ANNOTATOR_KEY = "hg-annotator";

function loadSaved(batch, annotator) {
  try {
    return JSON.parse(localStorage.getItem(storageKey(batch, annotator)) || "{}");
  } catch {
    return {};
  }
}

function LabelHeader({ text, done, total, leave, onLeave }) {
  return (
    <header className="hg-head labelling">
      <span className="count-text">{text}</span>
      <div className="bar-slot">
        {total > 0 && (
          <div className="hg-track" role="progressbar" aria-label="Answers labelled" aria-valuemin={0} aria-valuemax={total} aria-valuenow={done}>
            <i style={{ width: `${(100 * done) / total}%` }} />
          </div>
        )}
      </div>
      <a className="hg-link" href="#check" onClick={onLeave}>
        {leave}
      </a>
    </header>
  );
}

function Start({ data, code, tried, prog, onCode, onFile, onStart, onExport }) {
  const codeError = tried && !validAnnotator(code) && (code ? "Use letters, digits, - or _ only, and no spaces." : "Enter a short code to start.");
  return (
    <Row
      className="first top fill"
      page={
        <>
          <h1 className="hg-h1">Judge the tutor's answers yourself</h1>
          <p className="hg-guide under">You will see one answer at a time. The system's verdict stays hidden so it can't sway you.</p>
          <div className="label-start">
            <div>
              <span className="hg-lab">Answers to label</span>
              <div className="hg-bar tight">
                <FileButton accept=".jsonl,.json,.txt" onText={onFile}>
                  {data ? "Load a different batch" : "Load a batch"}
                </FileButton>
                <span className="hg-label" role="status">
                  {data?.items.length ? `${data.batch}: ${plural(data.items.length, "answer")}` : "The batch file you were sent (JSONL)"}
                </span>
              </div>
              {data && !data.items.length && <Message>This file has no answers to label.</Message>}
              {data?.errors.length > 0 && (
                <p className="hg-label skipped">
                  {plural(data.errors.length, "line")} skipped: {data.errors.slice(0, 3).join("; ")}
                </p>
              )}
              {tried && !data && <Message>Load a batch to start.</Message>}
            </div>
            <Field
              label="Your code"
              hint="Short, and not your name"
              autoComplete="off"
              spellCheck={false}
              maxLength={32}
              value={code}
              onChange={(e) => onCode(e.target.value.trim())}
              placeholder="T7"
              error={codeError}
            />
            <div className="hg-bar">
              <Button primary onClick={onStart}>
                {prog.done > 0 && prog.done < prog.total ? "Continue labelling" : "Start labelling"}
              </Button>
              {prog.done > 0 && <LinkButton onClick={onExport}>Export {plural(prog.done, "label")}</LinkButton>}
            </div>
            <p className="hg-label">Answers and labels stay in this browser until you export them.</p>
          </div>
        </>
      }
      margin={
        <>
          <h2>Your four choices</h2>
          <ol className="choices-key">
            {LABELS.map((l, i) => (
              <li key={l.key}>
                <strong>
                  {i + 1} {l.title}
                </strong>
                <br />
                <span className="hg-quiet">{l.hint}</span>
              </li>
            ))}
          </ol>
        </>
      }
    />
  );
}

function Finished({ total, code, onExport, onReview, onAnother }) {
  return (
    <Row
      className="first top fill"
      page={
        <>
          <h1 className="hg-h1">{total === 1 ? "The answer is labelled" : `All ${total} answers labelled`}</h1>
          <p className="hg-guide under">Your judgements are saved in this browser under code {code}. Export them to send them back.</p>
          <div className="hg-bar start">
            <Button primary onClick={onExport}>
              Export {plural(total, "label")}
            </Button>
            <Button onClick={onAnother}>Load another batch</Button>
            <LinkButton onClick={onReview}>Go through them again</LinkButton>
          </div>
        </>
      }
    />
  );
}

// Teachers label real tutor answers here (roadmap phase 12). Blind: no API call, no verdict shown.
export default function LabelView({ active }) {
  const [code, setCode] = useState(() => localStorage.getItem(ANNOTATOR_KEY) || "");
  const [data, setData] = useState(null); // { items, errors, batch }
  const [labels, setLabels] = useState({});
  const [idx, setIdx] = useState(0);
  const [view, setView] = useState("start"); // start, judge or done
  const [tried, setTried] = useState(false);

  const items = data?.items || [];
  const item = view === "judge" ? items[idx] : undefined;
  const entry = item ? labels[item.id] || {} : {};
  const prog = progress(items, labels);
  const wantsStep = needsStep(entry.label);
  const nextOpen = items.length ? nextUndone(items, labels, idx) : -1;

  const update = (patch) => {
    const next = { ...labels, [item.id]: { ...entry, ...patch, ts: new Date().toISOString() } };
    setLabels(next);
    localStorage.setItem(storageKey(data.batch, code), JSON.stringify(next));
  };
  const choose = (key) => update({ label: key, step: needsStep(key) ? entry.step : undefined });
  // A step can be picked before the judgement; picking one takes back "Correct" or "Can't tell".
  const pickStep = (i) => update({ step: entry.step === i ? undefined : i, label: wantsStep ? entry.label : undefined });
  const go = (i) => setIdx(Math.max(0, Math.min(items.length - 1, i)));

  const onCode = (value) => {
    setCode(value);
    localStorage.setItem(ANNOTATOR_KEY, value);
    if (data) setLabels(loadSaved(data.batch, value));
  };
  const onFile = (text, name) => {
    const parsed = parseBatch(text);
    const batch = parsed.batch || name.replace(/\.jsonl?$/i, "");
    setData({ ...parsed, batch });
    setLabels(loadSaved(batch, code));
  };
  const start = () => {
    setTried(true);
    if (!items.length || !validAnnotator(code)) return;
    const first = nextUndone(items, labels, items.length - 1);
    setIdx(Math.max(0, first));
    setView(first < 0 ? "done" : "judge");
    setTried(false);
  };
  const next = () => {
    if (!isDone(entry)) return;
    if (nextOpen < 0) setView("done");
    else setIdx(nextOpen);
    window.scrollTo(0, 0);
  };
  const exportLabels = () => download(`labels-${data.batch}-${code}.jsonl`, `${toJSONL(items, labels, code)}\n`, "application/x-ndjson");

  // Keys 1-4 choose, arrows move; ignored while typing. Re-subscribed each render (cheap) so the handler
  // always sees the current answer.
  useEffect(() => {
    if (!active || !item) return undefined;
    const onKey = (e) => {
      if (e.metaKey || e.ctrlKey || e.altKey || /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName)) return;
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

  const hint = wantsStep
    ? Number.isInteger(entry.step)
      ? `First wrong step: step ${entry.step + 1}.`
      : "Now select the first wrong step."
    : entry.label
      ? ""
      : Number.isInteger(entry.step)
        ? `Step ${entry.step + 1} selected. Choose 2 or 3.`
        : "Press 1 to 4, or choose.";

  return (
    <>
      <LabelHeader
        text={item ? `${prog.done} of ${prog.total} labelled` : "Label"}
        done={prog.done}
        total={item ? prog.total : 0}
        leave={item ? "Save and leave" : "Leave"}
        onLeave={() => setView("start")}
      />
      <main className="hg-main" id={active ? "main" : undefined}>
        {view === "start" && <Start {...{ data, code, tried, prog, onCode, onFile }} onStart={start} onExport={exportLabels} />}
        {view === "done" && (
          <Finished
            total={prog.total}
            code={code}
            onExport={exportLabels}
            onReview={() => {
              setIdx(0);
              setView("judge");
            }}
            onAnother={() => {
              setData(null);
              setLabels({});
              setView("start");
            }}
          />
        )}
        {item && (
          <Row
            className="first fill roomy"
            page={
              <>
                <div className="hg-label">
                  Question {idx + 1} of {items.length}
                  {item.studentLevel && `, ${item.studentLevel}`}
                </div>
                <h1 className="label-question">
                  <Maths src={item.question} />
                </h1>
                <div className="hg-label label-steps">{wantsStep ? "Tutor's answer. Select the first wrong step." : "Tutor's answer"}</div>
                <ol>
                  {item.steps.map((s, i) => (
                    <li key={i}>
                      <button type="button" className="hg-pick" aria-pressed={entry.step === i} onClick={() => pickStep(i)}>
                        <span className="hg-label n">Step {i + 1}</span>
                        <span className="b">
                          <Work parts={splitStep(s)} size="md" />
                        </span>
                        {entry.step === i && <span className="picked">First wrong step</span>}
                      </button>
                    </li>
                  ))}
                </ol>
              </>
            }
            margin={
              <>
                <h2 id="judge">Is the tutor right?</h2>
                <div role="group" aria-labelledby="judge" className="choices">
                  {LABELS.map((l, i) => (
                    <button key={l.key} type="button" className="hg-choice" aria-pressed={entry.label === l.key} onClick={() => choose(l.key)}>
                      <kbd>{i + 1}</kbd>
                      <span>{l.title}</span>
                    </button>
                  ))}
                </div>
                <p aria-live="polite" className="choice-hint">
                  {hint}
                </p>
                <Field as="textarea" label="Note" hint="Optional" rows={2} maxLength={2000} value={entry.note || ""} onChange={(e) => update({ note: e.target.value })} />
                <Button primary className="wide" onClick={next} disabled={!isDone(entry)}>
                  {nextOpen < 0 || (prog.total - prog.done === 0) ? "Finish" : "Next answer"}
                </Button>
                {idx > 0 && <LinkButton onClick={() => go(idx - 1)}>Back to the previous answer</LinkButton>}
              </>
            }
          />
        )}
      </main>
    </>
  );
}
