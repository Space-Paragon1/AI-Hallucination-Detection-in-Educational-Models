import { useState } from "react";
import { ACTIONS, STEP_STATUS, VERDICTS, featureName, featureValue, pct } from "../lib/format.js";
import Feedback from "./Feedback.jsx";
import RiskMeter from "./RiskMeter.jsx";

function VerdictBanner({ result }) {
  const action = ACTIONS[result.action];
  return (
    <div className={`verdict tone-${action.tone}`}>
      <span className="verdict-icon" aria-hidden="true">
        {action.icon}
      </span>
      <div>
        <p className="verdict-title">
          {action.label}: {VERDICTS[result.verdict]}
        </p>
        <p className="verdict-guidance">{result.guidance}</p>
      </div>
    </div>
  );
}

function Correction({ result }) {
  if (!result.correction && !result.claimed) return null;
  const wrong = result.verdict === "incorrect";
  return (
    <dl className="correction">
      {result.claimed && (
        <div>
          <dt>Answer claims</dt>
          <dd className={wrong ? "claimed-wrong" : undefined}>{result.claimed}</dd>
        </div>
      )}
      {result.correction && (
        <div>
          <dt>Verified answer</dt>
          <dd className="verified">{result.correction}</dd>
        </div>
      )}
    </dl>
  );
}

function StepTrace({ steps, checks }) {
  if (!steps.length) return null;
  const byStep = new Map();
  for (const c of checks) {
    if (c.step !== null && c.step !== undefined && c.status !== "pass") {
      byStep.set(c.step, [...(byStep.get(c.step) || []), c]);
    }
  }
  return (
    <section aria-labelledby="steps-h">
      <h3 id="steps-h">Step by step</h3>
      <ol className="steps">
        {steps.map((s) => (
          <li key={s.index} className={`step step-${s.status}`}>
            <span className="step-status" title={STEP_STATUS[s.status].label}>
              <span aria-hidden="true">{STEP_STATUS[s.status].icon}</span>
              <span className="sr-only">{STEP_STATUS[s.status].label}</span>
            </span>
            <div className="step-body">
              <code className="step-text">{s.text}</code>
              {(byStep.get(s.index) || []).map((c, i) => (
                <p key={i} className={`step-note note-${c.status}`}>
                  {c.message}
                </p>
              ))}
            </div>
          </li>
        ))}
      </ol>
    </section>
  );
}

function Checks({ checks, shown }) {
  const general = checks.filter((c) => (c.step === null || c.step === undefined) && !shown.includes(c.message));
  if (!general.length) return null;
  return (
    <section aria-labelledby="checks-h">
      <h3 id="checks-h">Checks</h3>
      <ul className="checks">
        {general.map((c, i) => (
          <li key={i} className={`check note-${c.status}`}>
            <span className={`badge badge-${c.status}`}>{c.status}</span>
            <span>{c.message}</span>
          </li>
        ))}
      </ul>
    </section>
  );
}

function Contributions({ contributions, features }) {
  const entries = Object.entries(contributions || {}).filter(([, v]) => Math.abs(v) >= 0.05);
  if (!entries.length) return null;
  const max = Math.max(...entries.map(([, v]) => Math.abs(v)));
  return (
    <section aria-labelledby="why-h">
      <h3 id="why-h">What moved the risk</h3>
      <p className="muted small">
        Each signal's pull on the model's log-odds, relative to a typical answer. Right raises risk, left lowers it. The verdict then bounds the
        final risk.
      </p>
      <ul className="contribs">
        {entries.map(([k, v]) => (
          <li key={k}>
            <span className="contrib-name">
              {featureName(k)}: <span className="muted">{featureValue(k, features[k])}</span>
            </span>
            <span className="contrib-bar" aria-hidden="true">
              <span
                className={v > 0 ? "contrib-up" : "contrib-down"}
                style={{ width: `${(Math.abs(v) / max) * 50}%`, [v > 0 ? "left" : "right"]: "50%" }}
              />
            </span>
            <span className="contrib-value">
              {v > 0 ? "+" : "−"}
              {Math.abs(v).toFixed(2)}
            </span>
          </li>
        ))}
      </ul>
    </section>
  );
}

function Details({ result }) {
  const [open, setOpen] = useState(false);
  return (
    <details className="details" open={open} onToggle={(e) => setOpen(e.currentTarget.open)}>
      <summary>Technical details</summary>
      <dl className="kv">
        <dt>Problem</dt>
        <dd>
          {result.problem.summary} <span className="muted">({result.problem.kind})</span>
        </dd>
        <dt>Risk source</dt>
        <dd>
          {result.model.source}
          {result.model.version ? `, model ${result.model.version}` : ""}
        </dd>
        <dt>Model probability</dt>
        <dd>
          {pct(result.model.model_risk, 1)} (clipped to {pct(result.model.evidence_bounds[0])}–{pct(result.model.evidence_bounds[1])} by the
          verdict)
        </dd>
        <dt>Latency</dt>
        <dd>{result.latency_ms.toFixed(1)} ms</dd>
        <dt>Request ID</dt>
        <dd>
          <code>{result.request_id}</code>
        </dd>
      </dl>
      {open && <pre className="json">{JSON.stringify(result.features, null, 2)}</pre>}
    </details>
  );
}

export default function ResultView({ result, input, onCopyLink }) {
  const [copied, setCopied] = useState(false);
  const reasons = result.reasons.filter((r) => !result.checks.some((c) => c.message === r && c.step !== null && c.step !== undefined));
  return (
    <article className="card result" aria-live="polite" aria-labelledby="result-h">
      <h2 id="result-h" className="sr-only">
        Result
      </h2>
      <VerdictBanner result={result} />
      {onCopyLink && (
        <button
          type="button"
          className="btn btn-ghost small copy-link"
          onClick={() => {
            onCopyLink();
            setCopied(true);
          }}
        >
          {copied ? "Link copied" : "Copy link to this check"}
        </button>
      )}
      <div className="result-grid">
        <RiskMeter risk={result.risk} thresholds={result.thresholds} action={result.action} />
        <Correction result={result} />
      </div>
      {reasons.length > 0 && (
        <ul className="reasons">
          {reasons.map((r, i) => (
            <li key={i}>{r}</li>
          ))}
        </ul>
      )}
      <StepTrace steps={result.steps} checks={result.checks} />
      <Checks checks={result.checks} shown={reasons} />
      <Contributions contributions={result.contributions} features={result.features} />
      <Details result={result} />
      <Feedback key={result.request_id} input={input} result={result} />
    </article>
  );
}
