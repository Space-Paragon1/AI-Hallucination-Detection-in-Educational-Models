import { useState } from "react";
import { classReport } from "../api/client.js";
import { download, parseBatchInput, toCSV } from "../lib/csv.js";
import { pct, verifiedAnswer } from "../lib/format.js";
import { SAMPLE_CLASS, itemsFromHistory, reportRows } from "../lib/report.js";
import { plural } from "../lib/words.js";
import { Bars, Button, FileButton, Icon, LinkButton, Mark, Maths, Message, OfflineNotice, Row, Segmented } from "./ui.jsx";

const VIEWS = [
  ["chart", "Chart"],
  ["table", "Table"],
];
const TALLY_LIMIT = 60; // beyond this, one icon per answer stops being readable
const QUEUE_SHOWN = 8;

function Start({ history, busy, errors, onText, onItems }) {
  return (
    <Row
      className="first top fill"
      page={
        <>
          <h1 className="hg-h1">See where the AI tutor went wrong with a class</h1>
          <p className="hg-guide under">Upload the answers the tutor gave. The report counts the tutor's mistakes. It does not grade students.</p>
          <div className="hg-bar start" aria-busy={busy}>
            <FileButton primary accept=".csv,.json,.jsonl,.txt" onText={onText} disabled={busy}>
              {busy ? "Checking" : "Upload answers"}
            </FileButton>
            <Button onClick={() => onText(SAMPLE_CLASS)} disabled={busy}>
              Use the sample class
            </Button>
            {history.length > 0 && (
              <LinkButton onClick={() => onItems(itemsFromHistory(history))} disabled={busy}>
                Use my {plural(history.length, "recent check")}
              </LinkButton>
            )}
          </div>
          {errors.length > 0 && <Message>{errors.slice(0, 3).join(" ")}</Message>}
        </>
      }
      margin={
        <>
          <h2>Each row needs</h2>
          <p className="hg-quiet under-s">A question and the tutor's answer, as CSV or JSON.</p>
          <h2 className="next">Add these to group the report</h2>
          <p className="hg-quiet under-s">A student code (student) and an assignment (group). Use codes, not names. Topics are worked out from the questions.</p>
        </>
      }
    />
  );
}

function Count({ children, value }) {
  return (
    <div className="count">
      <dt>{children}</dt>
      <dd>{value}</dd>
    </div>
  );
}

function Summary({ o }) {
  const kinds = [
    ["block", o.errors_found],
    ["review", o.unverified],
    ["allow", o.verified_correct],
  ].filter(([, n]) => n > 0);
  return (
    <Row
      as="section"
      className="first top"
      aria-label="Summary"
      page={
        <>
          <h1 className="hg-big">
            <b>
              {o.errors_found} of {o.n}
            </b>{" "}
            <span>tutor answers with a mistake found</span>
          </h1>
          <p className="hg-guide under">These are the AI tutor's mistakes, not the students'.</p>
          {o.n <= TALLY_LIMIT && (
            <ul className="hg-tally" aria-label={`${o.errors_found} with a mistake, ${o.unverified} not verified, ${o.verified_correct} verified correct`}>
              {kinds.flatMap(([kind, n], k) =>
                Array.from({ length: n }, (_, i) => (
                  <li key={`${kind}${i}`} className={`is-${kind}${i === 0 && k > 0 ? " gap" : ""}`}>
                    <Icon kind={kind} />
                  </li>
                )),
              )}
            </ul>
          )}
        </>
      }
      margin={
        <dl className="counts">
          <Count value={o.verified_correct}>
            <Mark outcome="allow">Verified correct</Mark>
          </Count>
          <Count value={o.unverified}>
            <Mark outcome="review">Not verified</Mark>
          </Count>
          <Count value={o.blocked}>
            <Mark outcome="block">Blocked</Mark>
          </Count>
          <Count value={o.right_answer_wrong_reasoning}>
            Right answer, invalid reasoning
            <br />
            <span className="hg-label">Already counted in the {o.errors_found}</span>
          </Count>
        </dl>
      }
    />
  );
}

/** columns: [[label, (row) => value, numeric?], ...]; the first column names the row. */
function Table({ columns, rows, keyOf, label }) {
  return (
    <div className="hg-scroll">
      <table className="hg-t" aria-label={label}>
        <thead>
          <tr>
            {columns.map(([name, , num]) => (
              <th key={name} scope="col" className={num ? "num" : undefined}>
                {name}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={keyOf(r)}>
              {columns.map(([name, value, num], i) =>
                i === 0 ? (
                  <th key={name} scope="row">
                    {value(r)}
                  </th>
                ) : (
                  <td key={name} className={num ? "num" : undefined}>
                    {value(r)}
                  </td>
                ),
              )}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Examples({ category, results, onOpen }) {
  return (
    <div className="kind-examples" aria-live="polite">
      <h3>{category.label}: what the tutor wrote</h3>
      <p className="hg-label">{category.explanation}</p>
      <ul>
        {category.examples.map((e) => {
          const { result } = results[e.index];
          const verified = verifiedAnswer(result);
          return (
            <li key={e.index}>
              <span className="q">
                <Maths src={e.question} />
              </span>
              {result.claimed && (
                <span className="pair">
                  <span className="hg-label">Tutor </span>
                  <span className="tutor">
                    <Maths src={result.claimed} />
                  </span>
                </span>
              )}
              {verified && result.verdict === "incorrect" && (
                <span className="pair">
                  <span className="hg-label">Verified </span>
                  <Maths src={verified} />
                </span>
              )}
              <p className="hg-label why">
                <Maths src={e.message} />
              </p>
              <LinkButton onClick={() => onOpen(e.index)} aria-label={`Open the check for: ${e.question}`}>
                Open check
              </LinkButton>
            </li>
          );
        })}
      </ul>
    </div>
  );
}

function Mistakes({ report, onOpen }) {
  const [kindView, setKindView] = useState("chart");
  const [topicView, setTopicView] = useState("chart");
  const [picked, setPicked] = useState(report.categories[0]?.code);
  const category = report.categories.find((c) => c.code === picked);
  return (
    <Row
      as="section"
      className="block-s"
      aria-label="Mistakes"
      page={
        report.categories.length === 0 ? (
          <>
            <h2 className="title">Kinds of mistake</h2>
            <p className="hg-label">No mistakes were found in these answers.</p>
          </>
        ) : (
          <>
            <div className="hg-headbar">
              <h2>Kinds of mistake</h2>
              <Segmented label="Show kinds of mistake as" options={VIEWS} value={kindView} onChange={setKindView} />
            </div>
            <p className="hg-label">Select one to see examples. An answer with two kinds is counted in both.</p>
            {kindView === "chart" ? (
              <Bars
                rows={report.categories.map((c) => ({ key: c.code, name: c.label, value: c.count, tip: `${c.label}: ${plural(c.count, "tutor answer")}` }))}
                selected={picked}
                onSelect={setPicked}
              />
            ) : (
              <Table
                label="Kinds of mistake"
                rows={report.categories}
                keyOf={(c) => c.code}
                columns={[
                  ["Kind of mistake", (c) => <LinkButton onClick={() => setPicked(c.code)}>{c.label}</LinkButton>],
                  ["Tutor answers", (c) => c.count, true],
                ]}
              />
            )}
            {category && <Examples category={category} results={report.results} onOpen={onOpen} />}
          </>
        )
      }
      margin={
        <>
          <div className="hg-headbar">
            <h2>By topic</h2>
            <Segmented label="Show topics as" options={VIEWS} value={topicView} onChange={setTopicView} />
          </div>
          {topicView === "chart" ? (
            <>
              <p className="hg-label">Tutor answers with a mistake.</p>
              <Bars
                narrow
                rows={report.topics.map((t) => ({
                  key: t.topic,
                  name: t.topic,
                  value: t.errors_found,
                  note: `${t.errors_found} of ${t.n}`,
                  tip: `${t.topic}: ${t.errors_found} of ${plural(t.n, "tutor answer")} had a mistake`,
                }))}
              />
            </>
          ) : (
            <Table
              label="Mistakes by topic"
              rows={report.topics}
              keyOf={(t) => t.topic}
              columns={[
                ["Topic", (t) => t.topic],
                ["Answers", (t) => t.n, true],
                ["Mistakes", (t) => t.errors_found, true],
              ]}
            />
          )}
        </>
      }
    />
  );
}

function ReviewFirst({ queue, onOpen }) {
  const [all, setAll] = useState(false);
  if (!queue.length) return null;
  const shown = all ? queue : queue.slice(0, QUEUE_SHOWN);
  return (
    <Row
      as="section"
      aria-label="Review first"
      middle
      page={
        <>
          <h2 className="title">Review first</h2>
          <p className="hg-label">Answers that could not be verified, most likely to be wrong first.</p>
          <ol className="queue">
            {shown.map((q) => (
              <li key={q.index}>
                <span className="q">
                  <Maths src={q.question} />
                </span>
                <strong>Risk {pct(q.risk)}</strong>
                <LinkButton onClick={() => onOpen(q.index)} aria-label={`Open the check for: ${q.question}`}>
                  Open check
                </LinkButton>
              </li>
            ))}
          </ol>
          {queue.length > QUEUE_SHOWN && <LinkButton onClick={() => setAll(!all)}>{all ? "Show fewer" : `Show all ${queue.length}`}</LinkButton>}
        </>
      }
      margin={
        <>
          <Mark outcome="review">Could not be verified</Mark>
          <p className="hg-label">
            {plural(queue.length, "answer")} {queue.length === 1 ? "needs" : "need"} a person to look.
          </p>
        </>
      }
    />
  );
}

function Groups({ report }) {
  const students = report.students.length > 0 && (
    <>
      <h2 className="title">Tutor answers by student</h2>
      <p className="hg-label below">How often the tutor got it wrong for each student.</p>
      <Table
        label="Tutor answers by student"
        rows={report.students}
        keyOf={(s) => s.name}
        columns={[
          ["Student code", (s) => s.name],
          ["Tutor answers", (s) => s.n, true],
          ["Tutor mistakes", (s) => s.errors_found, true],
          ["Not verified", (s) => s.sent_to_review, true],
        ]}
      />
    </>
  );
  const groups = report.groups.length > 0 && (
    <>
      <h2 className="title">By assignment</h2>
      <p className="hg-label below">The same {plural(report.overview.n, "answer")}.</p>
      <Table
        label="Tutor mistakes by assignment"
        rows={report.groups}
        keyOf={(g) => g.name}
        columns={[
          ["Assignment", (g) => g.name],
          ["Answers", (g) => g.n, true],
          ["Mistakes", (g) => g.errors_found, true],
        ]}
      />
    </>
  );
  if (!students && !groups) return null;
  return <Row as="section" className="block-s" aria-label="Breakdown" page={students || groups} margin={students && groups} />;
}

export default function ClassReport({ history, maxItems = 500, onOpen }) {
  const [state, setState] = useState(null); // { report, items }
  const [errors, setErrors] = useState([]);
  const [offline, setOffline] = useState(null); // the items to retry
  const [busy, setBusy] = useState(false);

  const run = async (items) => {
    setErrors([]);
    setOffline(null);
    if (items.length > maxItems) return setErrors([`That is ${items.length} answers. The limit is ${maxItems}.`]);
    setBusy(true);
    try {
      setState({ report: await classReport(items), items });
      window.scrollTo(0, 0);
    } catch (err) {
      if (err.offline) setOffline(items);
      else setErrors([err.message]);
    } finally {
      setBusy(false);
    }
  };
  const onText = (text) => {
    const { items, errors: problems } = parseBatchInput(text);
    if (problems.length || !items.length) return setErrors(problems.length ? problems : ["This file has no answers."]);
    return run(items);
  };

  if (!state) {
    return (
      <>
        {offline && <OfflineNotice onRetry={() => run(offline)}>The report has not been made. Your answers are still here.</OfflineNotice>}
        <Start history={history} busy={busy} errors={errors} onText={onText} onItems={run} />
      </>
    );
  }
  const { report, items } = state;
  const open = (index) => onOpen(items[index], report.results[index].result);
  const exportCSV = () => {
    const rows = reportRows(report, items);
    download("class-report.csv", toCSV(rows, Object.keys(rows[0])), "text/csv");
  };
  const exportJSON = () => download("class-report.json", JSON.stringify({ ...report, results: undefined }, null, 2), "application/json");
  return (
    <>
      <Summary o={report.overview} />
      <Mistakes report={report} onOpen={open} />
      <ReviewFirst queue={report.review_queue} onOpen={open} />
      <Groups report={report} />
      <Row
        as="section"
        className="foot"
        aria-label="Export"
        page={
          <div className="hg-bar tight">
            <Button onClick={exportCSV}>Export CSV</Button>
            <Button onClick={exportJSON}>Export JSON</Button>
          </div>
        }
        margin={<LinkButton onClick={() => setState(null)}>Load another class</LinkButton>}
      />
    </>
  );
}
