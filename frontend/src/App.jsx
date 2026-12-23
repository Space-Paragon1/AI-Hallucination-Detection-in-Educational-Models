import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import { getHealth, getMeta, scoreAnswer, watchReachable } from "./api/client.js";
import AnswerForm from "./components/AnswerForm.jsx";
import BatchView from "./components/BatchView.jsx";
import ClassReport from "./components/ClassReport.jsx";
import Header from "./components/Header.jsx";
import LabelView from "./components/LabelView.jsx";
import LiveCheck from "./components/LiveCheck.jsx";
import ResultView, { Intro, LoadingView } from "./components/ResultView.jsx";
import { Message, OfflineNotice, Row } from "./components/ui.jsx";
import { download, toCSV } from "./lib/csv.js";
import { LIVE_EXAMPLE } from "./lib/examples.js";
import { addToHistory, loadHistory, saveHistory } from "./lib/history.js";
import { SCREENS } from "./lib/screens.js";

const FALLBACK_LEVELS = ["Pre-Algebra", "Algebra I", "Algebra II", "Precalculus", "Calculus"];
const EMPTY = { question: "", modelAnswer: "", studentLevel: "" };
const RETRY_MS = 5000;
const SLOW_MS = 250; // most checks take milliseconds; only a slower one gets the "Checking" page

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

// The screen is in the address (#live), so links, the back button and reloading all work.
const onHash = (fn) => {
  window.addEventListener("hashchange", fn);
  return () => window.removeEventListener("hashchange", fn);
};
const screenNow = () => {
  const id = window.location.hash.slice(1);
  return SCREENS.some(([s]) => s === id) ? id : "check";
};
const useScreen = () => useSyncExternalStore(onHash, screenNow);
const goTo = (screen) => {
  window.location.hash = screen;
};

const darkQuery = () => window.matchMedia("(prefers-color-scheme: dark)");
const onScheme = (fn) => {
  const q = darkQuery();
  q.addEventListener("change", fn);
  return () => q.removeEventListener("change", fn);
};
const useTheme = () => useSyncExternalStore(onScheme, () => (darkQuery().matches ? "dark" : "light"));

export default function App() {
  const screen = useScreen();
  const theme = useTheme();
  const [input, setInput] = useState(() => inputFromUrl() || EMPTY);
  const [current, setCurrent] = useState(null); // { id, input, result }
  const [editing, setEditing] = useState(true);
  const [loading, setLoading] = useState(false);
  const [slow, setSlow] = useState(false);
  const [error, setError] = useState(null);
  const [history, setHistory] = useState(loadHistory);
  const [online, setOnline] = useState(null); // null until the API has answered or failed to
  const [health, setHealth] = useState(null);
  const [meta, setMeta] = useState(null);
  const [liveForm, setLiveForm] = useState(false);
  const [visited, setVisited] = useState(() => new Set([screen]));
  const inFlight = useRef(null);
  const autoRun = useRef(Boolean(inputFromUrl()));

  // Batch, report and label stay mounted once opened, so going to a check and back loses nothing.
  if (!visited.has(screen)) setVisited(new Set(visited).add(screen));

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);
  useEffect(() => {
    window.scrollTo(0, 0);
  }, [screen]);

  useEffect(() => watchReachable(setOnline), []);

  // Version and limits, once; and while the API is away, a quiet look for its return.
  useEffect(() => {
    if (meta && health) return undefined;
    const ctl = new AbortController();
    const load = () => {
      getHealth(ctl.signal).then(setHealth, () => {});
      getMeta(ctl.signal).then(setMeta, () => {});
    };
    load();
    const id = setInterval(load, RETRY_MS);
    return () => {
      clearInterval(id);
      ctl.abort();
    };
  }, [meta, health]);
  useEffect(() => {
    if (online !== false) return undefined;
    const id = setInterval(() => getHealth().then(setHealth, () => {}), RETRY_MS);
    return () => clearInterval(id);
  }, [online]);

  useEffect(() => saveHistory(history), [history]);

  const submit = async (override) => {
    inFlight.current?.abort();
    const ctl = new AbortController();
    inFlight.current = ctl;
    const snapshot = { ...(override || input) };
    if (override) setInput(snapshot);
    setLoading(true);
    setError(null);
    const timer = setTimeout(() => setSlow(true), SLOW_MS);
    try {
      const result = await scoreAnswer(snapshot, ctl.signal);
      const entry = { id: result.request_id || String(Date.now()), time: new Date().toISOString(), input: snapshot, result };
      setCurrent(entry);
      setEditing(false);
      setHistory((h) => addToHistory(h, entry));
    } catch (e) {
      if (e.name === "AbortError") return;
      setEditing(true);
      setError(e);
    } finally {
      clearTimeout(timer);
      if (inFlight.current === ctl) {
        setLoading(false);
        setSlow(false);
      }
    }
  };

  useEffect(() => {
    if (autoRun.current) {
      autoRun.current = false;
      submit(inputFromUrl());
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const select = (entry) => {
    goTo("check");
    setInput(entry.input);
    setCurrent(entry);
    setEditing(false);
    setError(null);
  };

  const openFromReport = (item, result) =>
    select({
      id: result.request_id ? `${result.request_id}-${item.id}` : `report-${item.id}`,
      time: new Date().toISOString(),
      input: { question: item.question, modelAnswer: item.model_answer, studentLevel: item.student_level || "" },
      result,
    });

  const levels = meta?.student_levels || FALLBACK_LEVELS;
  const limits = meta?.limits;
  const form = { value: input, onChange: setInput, levels, limits };
  const hasInput = input.question.trim() && input.modelAnswer.trim();
  const liveInput = hasInput ? input : { question: LIVE_EXAMPLE.question, modelAnswer: LIVE_EXAMPLE.answer, studentLevel: LIVE_EXAMPLE.level };

  return (
    <div className="hg" data-theme={theme}>
      <div className="hg-col">
        <a
          href="#main"
          className="skip-link"
          onClick={(e) => {
            e.preventDefault(); // the address holds the screen, so "#main" must not replace it
            document.getElementById("main")?.focus();
          }}
        >
          Skip to content
        </a>
        {screen !== "label" && (
          <Header
            current={screen}
            online={online}
            version={health?.version}
            history={history}
            onSelect={select}
            onClear={() => setHistory([])}
            onExport={(fmt) => exportHistory(history, fmt)}
          />
        )}

        {screen === "check" && (
          <main className="hg-main" id="main" tabIndex={-1}>
            {loading && slow ? (
              <LoadingView input={input} />
            ) : current && !editing ? (
              <ResultView
                key={current.id}
                result={current.result}
                askFeedback={meta?.feedback !== false}
                input={current.input}
                onEdit={() => setEditing(true)}
                onCopyLink={() => navigator.clipboard?.writeText(linkFor(current.input)) ?? Promise.reject(new Error("No clipboard"))}
              />
            ) : (
              <>
                {online === false && (
                  <OfflineNotice onRetry={hasInput ? () => submit() : undefined}>
                    {hasInput ? "This answer has not been checked. What you typed is still here." : "Answers can't be checked until it is back."}
                  </OfflineNotice>
                )}
                <Intro />
                {error && !error.offline && <Row className="slim" page={<Message>{error.message}</Message>} />}
                <AnswerForm {...form} onSubmit={() => submit()} busy={loading} onExample={submit} />
              </>
            )}
          </main>
        )}

        {screen === "live" && (
          <main className="hg-main" id="main" tabIndex={-1}>
            {liveForm ? (
              <>
                <Row
                  className="first top"
                  page={
                    <>
                      <h1 className="hg-h1">Choose an answer to play</h1>
                      <p className="hg-guide under">It will be replayed as if the tutor were typing it.</p>
                    </>
                  }
                />
                <AnswerForm
                  {...form}
                  submitLabel="Use this answer"
                  onSubmit={() => setLiveForm(false)}
                  onExample={(ex) => {
                    setInput(ex);
                    setLiveForm(false);
                  }}
                />
              </>
            ) : (
              <LiveCheck
                key={`${liveInput.question}\u0000${liveInput.modelAnswer}\u0000${liveInput.studentLevel}`}
                input={liveInput}
                onChangeAnswer={() => setLiveForm(true)}
                onOpenFull={() => {
                  goTo("check");
                  submit(liveInput);
                }}
              />
            )}
          </main>
        )}

        {visited.has("batch") && (
          <main className="hg-main" id={screen === "batch" ? "main" : undefined} tabIndex={-1} hidden={screen !== "batch"}>
            <BatchView maxItems={limits?.max_batch_items || 100} />
          </main>
        )}
        {visited.has("report") && (
          <main className="hg-main" id={screen === "report" ? "main" : undefined} tabIndex={-1} hidden={screen !== "report"}>
            <ClassReport history={history} maxItems={limits?.max_report_items || 500} onOpen={openFromReport} />
          </main>
        )}
        {visited.has("label") && (
          <div className="contents" hidden={screen !== "label"}>
            <LabelView active={screen === "label"} />
          </div>
        )}
      </div>
    </div>
  );
}
