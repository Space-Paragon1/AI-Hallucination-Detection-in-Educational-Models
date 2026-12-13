import { useEffect, useRef, useState } from "react";
import { getHealth, getMeta, scoreAnswer } from "./api/client.js";
import AnswerForm from "./components/AnswerForm.jsx";
import BatchView from "./components/BatchView.jsx";
import ClassReport from "./components/ClassReport.jsx";
import HistoryPanel from "./components/HistoryPanel.jsx";
import LabelView from "./components/LabelView.jsx";
import LiveCheck from "./components/LiveCheck.jsx";
import ResultView from "./components/ResultView.jsx";
import { download, toCSV } from "./lib/csv.js";
import { addToHistory, loadHistory, saveHistory } from "./lib/history.js";

const FALLBACK_LEVELS = ["Pre-Algebra", "Algebra I", "Algebra II", "Precalculus", "Calculus"];
const EMPTY = { question: "", modelAnswer: "", studentLevel: "" };

// Shareable deep link: ?q=<question>&a=<answer>&level=<level> pre-fills and runs a check.
function inputFromUrl() {
  const p = new URLSearchParams(window.location.search);
  if (!p.get("q") || !p.get("a")) return null;
  return { question: p.get("q"), modelAnswer: p.get("a"), studentLevel: p.get("level") || "" };
}

function linkFor(input) {
  const p = new URLSearchParams({ q: input.question, a: input.modelAnswer });
  if (input.studentLevel) p.set("level", input.studentLevel);
  return `${window.location.origin}${window.location.pathname}?${p}`;
}

function exportHistory(history, format) {
  if (format === "json") {
    download("hallucination-guard-history.json", JSON.stringify(history, null, 2), "application/json");
    return;
  }
  const rows = history.map((h) => ({
    time: h.time,
    question: h.input.question,
    model_answer: h.input.modelAnswer,
    student_level: h.input.studentLevel,
    verdict: h.result.verdict,
    action: h.result.action,
    risk: h.result.risk,
    claimed: h.result.claimed,
    correction: h.result.correction,
    reasons: h.result.reasons.join(" | "),
  }));
  download("hallucination-guard-history.csv", toCSV(rows, Object.keys(rows[0] || { time: "" })), "text/csv");
}

export default function App() {
  const [tab, setTab] = useState("single");
  const [input, setInput] = useState(() => inputFromUrl() || EMPTY);
  const [current, setCurrent] = useState(null); // { id, input, result }
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [history, setHistory] = useState(loadHistory);
  const [health, setHealth] = useState(null);
  const [meta, setMeta] = useState(null);
  const inFlight = useRef(null);
  const autoRun = useRef(Boolean(inputFromUrl()));

  useEffect(() => {
    const ctl = new AbortController();
    getHealth(ctl.signal)
      .then(setHealth)
      .catch((e) => e.name !== "AbortError" && setHealth({ ok: false }));
    getMeta(ctl.signal)
      .then(setMeta)
      .catch(() => {});
    return () => ctl.abort();
  }, []);

  useEffect(() => saveHistory(history), [history]);

  const submit = async (override) => {
    inFlight.current?.abort();
    const ctl = new AbortController();
    inFlight.current = ctl;
    setLoading(true);
    setError(null);
    const snapshot = { ...(override || input) };
    try {
      const result = await scoreAnswer(snapshot, ctl.signal);
      const entry = { id: result.request_id || String(Date.now()), time: new Date().toISOString(), input: snapshot, result };
      setCurrent(entry);
      setHistory((h) => addToHistory(h, entry));
      setHealth((h) => (h && h.ok ? h : { ok: true }));
    } catch (e) {
      if (e.name !== "AbortError") setError(e.message);
    } finally {
      if (inFlight.current === ctl) setLoading(false);
    }
  };

  useEffect(() => {
    if (autoRun.current) {
      autoRun.current = false;
      submit(inputFromUrl());
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const copyLink = () => navigator.clipboard?.writeText(linkFor(current.input));

  const select = (entry) => {
    setTab("single");
    setInput(entry.input);
    setCurrent(entry);
    setError(null);
  };

  const openFromReport = (item, result) => {
    select({
      id: result.request_id ? `${result.request_id}-${item.id}` : `report-${item.id}`,
      time: new Date().toISOString(),
      input: { question: item.question, modelAnswer: item.model_answer, studentLevel: item.student_level || "" },
      result,
    });
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  const levels = meta?.student_levels || FALLBACK_LEVELS;

  return (
    <div className="shell">
      <a href="#main" className="skip-link">
        Skip to content
      </a>
      <header className="topbar">
        <div className="brand">
          <img src="/favicon.svg" alt="" width="28" height="28" />
          <div>
            <h1>Hallucination Guard</h1>
            <p className="muted small">Checks AI math tutor answers before students see them</p>
          </div>
        </div>
        <div className="status" role="status">
          {health === null ? (
            <span className="muted small">Connecting…</span>
          ) : health.ok ? (
            <span className="pill tone-good">
              <span aria-hidden="true">●</span> API {health.version || ""}
              {health.model_version ? ` · model ${health.model_version.split("+")[0]}` : ""}
            </span>
          ) : (
            <span className="pill tone-critical">
              <span aria-hidden="true">●</span> API offline: run <code>make api</code>
            </span>
          )}
          <a className="btn btn-ghost small" href="/docs" target="_blank" rel="noreferrer">
            API docs
          </a>
        </div>
      </header>

      <div className="layout">
        <HistoryPanel
          history={history}
          activeId={current?.id}
          onSelect={select}
          onClear={() => setHistory([])}
          onExport={(fmt) => exportHistory(history, fmt)}
        />
        <main id="main" className="main">
          <div className="tabs" role="tablist" aria-label="Mode">
            {[
              ["single", "Check one answer"],
              ["live", "Live check"],
              ["batch", "Batch"],
              ["report", "Class report"],
              ["label", "Label"],
            ].map(([key, label]) => (
              <button
                key={key}
                role="tab"
                id={`tab-${key}`}
                aria-selected={tab === key}
                aria-controls={`panel-${key}`}
                className="tab"
                onClick={() => setTab(key)}
              >
                {label}
              </button>
            ))}
          </div>

          <div id="panel-single" role="tabpanel" aria-labelledby="tab-single" hidden={tab !== "single"}>
            <AnswerForm value={input} onChange={setInput} onSubmit={() => submit()} loading={loading} levels={levels} limits={meta?.limits} />
            {error && (
              <p className="card error" role="alert">
                {error}
              </p>
            )}
            {current && !loading && <ResultView result={current.result} input={current.input} onCopyLink={copyLink} />}
            {loading && <div className="card skeleton" aria-hidden="true" />}
          </div>
          <div id="panel-live" role="tabpanel" aria-labelledby="tab-live" hidden={tab !== "live"}>
            {tab === "live" && (
              <>
                <AnswerForm value={input} onChange={setInput} loading={false} levels={levels} limits={meta?.limits} />
                <LiveCheck
                  key={`${input.question}\u0000${input.modelAnswer}\u0000${input.studentLevel}`}
                  input={input}
                  onOpenFull={() => {
                    setTab("single");
                    submit(input);
                  }}
                />
              </>
            )}
          </div>
          <div id="panel-batch" role="tabpanel" aria-labelledby="tab-batch" hidden={tab !== "batch"}>
            {tab === "batch" && <BatchView maxItems={meta?.limits?.max_batch_items || 100} />}
          </div>
          <div id="panel-report" role="tabpanel" aria-labelledby="tab-report" hidden={tab !== "report"}>
            {tab === "report" && <ClassReport history={history} maxItems={meta?.limits?.max_report_items || 500} onOpen={openFromReport} />}
          </div>
          <div id="panel-label" role="tabpanel" aria-labelledby="tab-label" hidden={tab !== "label"}>
            {tab === "label" && <LabelView />}
          </div>
        </main>
      </div>
    </div>
  );
}
