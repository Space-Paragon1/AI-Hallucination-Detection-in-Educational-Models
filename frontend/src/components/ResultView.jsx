import { useEffect, useRef, useState } from "react";
import { FOLD_ABOVE, claimSize, draftSteps, foldRows, headline, noAnswerReason, outcomeOf, sizeFor, stepRows } from "../lib/check.js";
import { VERDICTS, featureName, featureValue, modelNote, pct, verifiedAnswer } from "../lib/format.js";
import { splitStep } from "../lib/maths.js";
import Feedback from "./Feedback.jsx";
import { Blank, Icon, LinkButton, Maths, QuestionRow, Row, Step, Verdict } from "./ui.jsx";

function Claims({ result }) {
  const verified = verifiedAnswer(result);
  return (
    <div className={`hg-claims ${claimSize(result.claimed, verified)}`}>
      {result.claimed && (
        <div>
          <div className="hg-label">Tutor claimed</div>
          <div className="v claimed">
            <Maths src={result.claimed} />
          </div>
        </div>
      )}
      <div>
        <div className="hg-label">Verified answer</div>
        <div className="v verified">{verified ? <Maths src={verified} /> : <p className="nothing">{noAnswerReason(result)}</p>}</div>
      </div>
    </div>
  );
}

function RiskRuler({ risk, outcome, thresholds }) {
  const [review, block] = [thresholds.medium, thresholds.high].map((t) => Math.round(t * 100));
  return (
    <div className={`is-${outcome}`}>
      <div className="risk-head">
        <h2>Hallucination risk</h2>
        <span className="hg-risk-n">{pct(risk)}</span>
      </div>
      <div className="hg-ruler" role="img" aria-label={`Risk ${pct(risk)}. Review starts at ${review}%, block starts at ${block}%.`}>
        <div className="bar" />
        <div className="t end" style={{ left: 0 }} />
        <div className="t" style={{ left: `${review}%` }} />
        <div className="t" style={{ left: `${block}%` }} />
        <div className="t end" style={{ right: 0 }} />
        <div className="dot" style={{ left: `${risk * 100}%` }} />
        <div className="l" style={{ left: 0 }}>
          0%
        </div>
        <div className="l" style={{ left: `${review}%` }}>
          Review <span className="hg-long">from </span>
          {review}%
        </div>
        <div className="l" style={{ left: `${block}%` }}>
          Block <span className="hg-long">from </span>
          {block}%
        </div>
      </div>
    </div>
  );
}

const CHECK_WORD = { pass: "Passed", fail: "Failed", warn: "Warning", inconclusive: "Could not decide" };

function Facts({ rows }) {
  return (
    <dl className="facts">
      {rows.map(([k, v], i) => (
        <div key={i}>
          <dt className="hg-quiet">{k}</dt>
          <dd>{v}</dd>
        </div>
      ))}
    </dl>
  );
}

function panelsFor(result) {
  const checks = result.checks.filter((c) => c.step === null || c.step === undefined);
  const moved = Object.entries(result.contributions || {}).filter(([, v]) => Math.abs(v) >= 0.05);
  const { model, problem } = result;
  return [
    checks.length > 0 && {
      id: "checks",
      name: "Other checks",
      body: <Facts rows={checks.map((c) => [<Maths key="m" src={c.message} />, CHECK_WORD[c.status] || c.status])} />,
    },
    moved.length > 0 && {
      id: "risk",
      name: "What moved the risk",
      body: (
        <>
          <p className="hg-label">
            Compared with a typical answer, on the risk model's own scale. The verdict then sets the range the final risk can fall in.
          </p>
          <Facts
            rows={moved.map(([k, v]) => [
              `${featureName(k)}: ${featureValue(k, result.features?.[k])}`,
              <>
                Pushes {v > 0 ? "up" : "down"} <span className="amount">{Math.abs(v).toFixed(1)}</span>
              </>,
            ])}
          />
        </>
      ),
    },
    {
      id: "tech",
      name: "Technical details",
      body: (
        <>
          <Facts
            rows={[
              ["Problem type", problem.kind],
              ["Read as", problem.summary],
              ["Risk source", model.source],
              ["Model version", model.version || "None"],
              ["Model probability", pct(model.model_risk, 1)],
              ["Latency", `${result.latency_ms.toFixed(1)} ms`],
              ["Request ID", <code key="id">{result.request_id}</code>],
            ]}
          />
          <p className="hg-label">Model probability: {modelNote(model)}.</p>
          {result.features && (
            <details className="raw-signals">
              <summary>All signals as JSON</summary>
              <pre>{JSON.stringify(result.features, null, 2)}</pre>
            </details>
          )}
        </>
      ),
    },
  ].filter(Boolean);
}

function Details({ result }) {
  const [open, setOpen] = useState({});
  const panels = panelsFor(result);
  return (
    <>
      <div className="hg-bar panels">
        {panels.map((p) => (
          <LinkButton key={p.id} className="plain" aria-expanded={Boolean(open[p.id])} onClick={() => setOpen({ ...open, [p.id]: !open[p.id] })}>
            <svg className="chev" viewBox="0 0 10 10" aria-hidden="true">
              <path d="M3 1l4 4-4 4" fill="none" stroke="currentColor" strokeWidth="2" />
            </svg>
            {p.name}
          </LinkButton>
        ))}
      </div>
      {panels
        .filter((p) => open[p.id])
        .map((p) => (
          <section key={p.id} className="panel" aria-label={p.name}>
            <h3>{p.name}</h3>
            {p.body}
          </section>
        ))}
    </>
  );
}

function Working({ result }) {
  const [all, setAll] = useState(false);
  const rows = stepRows(result);
  const long = rows.length > FOLD_ABOVE;
  const size = sizeFor(rows);
  const shown = long && !all ? foldRows(rows) : rows;
  const toggleAt = shown.findIndex((r) => (all ? true : r.group));
  const toggle = <LinkButton onClick={() => setAll(!all)}>{all ? "Show fewer steps" : `Show all ${rows.length} steps`}</LinkButton>;
  return (
    <ol aria-label="The tutor's working">
      {shown.map((r, i) =>
        r.group ? (
          <Step
            key={`g${r.from}`}
            className="group"
            row={{ label: "Steps", parts: { note: `${r.from} to ${r.to}` }, status: r.status, word: r.word }}
          >
            {i === toggleAt && toggle}
          </Step>
        ) : (
          <Step key={r.n} row={r} size={size} compact={long}>
            {long && i === toggleAt && toggle}
          </Step>
        ),
      )}
    </ol>
  );
}

export function LoadingView({ input }) {
  const lines = draftSteps(input.modelAnswer);
  return (
    <>
      <Row
        as="section"
        className="first top"
        aria-label="Outcome"
        aria-live="polite"
        page={
          <Verdict outcome="none" icon="pending" title="Checking">
            {lines.length === 1 ? "Checking the answer with exact math." : `Checking ${lines.length} lines with exact math.`}
          </Verdict>
        }
        margin={
          <div className="hg-claims">
            <div>
              <div className="hg-label">Verified answer</div>
              <div className="v verified">
                <p className="nothing">Working it out</p>
              </div>
            </div>
          </div>
        }
      />
      <QuestionRow question={input.question} />
      <ol aria-label="The tutor's working">
        {lines.map((line, i) => (
          <Step
            key={i}
            compact={lines.length > FOLD_ABOVE}
            size="md"
            row={{ label: lines.length === 1 ? "Answer" : `Step ${i + 1}`, parts: splitStep(line), status: "pending", word: "Checking" }}
          />
        ))}
      </ol>
      <Blank />
    </>
  );
}

export default function ResultView({ result, input, askFeedback = true, onEdit, onCopyLink }) {
  const [copied, setCopied] = useState(null); // null, true or false
  const title = useRef(null);
  const outcome = outcomeOf(result);
  const head = headline(result, VERDICTS);

  // A new result takes focus, so keyboard and screen reader users land on the outcome.
  useEffect(() => {
    window.scrollTo(0, 0);
    title.current?.focus({ preventScroll: true });
  }, []);

  const copy = () =>
    onCopyLink().then(
      () => setCopied(true),
      () => setCopied(false),
    );

  return (
    <>
      <Row
        as="section"
        className="first top"
        aria-label="Outcome"
        page={
          <Verdict outcome={outcome} title={head.title} titleRef={title}>
            <strong>{head.guidance}</strong> <Maths src={head.detail} />
          </Verdict>
        }
        margin={<Claims result={result} />}
      />
      <QuestionRow question={input.question}>
        <LinkButton onClick={onEdit}>Edit and check again</LinkButton>
        <LinkButton onClick={copy} aria-live="polite">
          {copied === null ? "Copy link to this check" : copied ? "Link copied" : "Link could not be copied"}
        </LinkButton>
      </QuestionRow>
      <Working result={result} />
      <Row
        as="section"
        className="foot"
        aria-label="Risk, details and feedback"
        page={
          <>
            <RiskRuler risk={result.risk} outcome={outcome} thresholds={result.thresholds} />
            <Details result={result} />
          </>
        }
        margin={askFeedback && <Feedback input={input} result={result} />}
      />
      <Blank />
    </>
  );
}

export function Intro() {
  return (
    <Row
      className="first top"
      middle
      page={
        <>
          <h1 className="hg-h1">Check a tutor's math before a student sees it</h1>
          <p className="hg-guide under">AI tutors can be wrong and sound certain. Each step here is checked with exact math. When it can't be sure, it says so.</p>
        </>
      }
      margin={
        <ul className="stack">
          {[
            ["allow", "Allow", "Safe to show"],
            ["review", "Review", "Show with caution"],
            ["block", "Block", "Do not show"],
          ].map(([kind, name, meaning]) => (
            <li key={kind} className={`hg-mark is-${kind}`}>
              <Icon kind={kind} />
              <span>
                {name} <span className="hg-quiet hint">{meaning}</span>
              </span>
            </li>
          ))}
        </ul>
      }
    />
  );
}
