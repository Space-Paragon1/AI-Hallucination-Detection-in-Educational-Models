import { useRef, useState } from "react";
import { classReport } from "../api/client.js";
import { download, parseBatchInput, toCSV } from "../lib/csv.js";
import { ACTIONS, VERDICTS, pct } from "../lib/format.js";
import { SAMPLE_CLASS, itemsFromHistory, rateText, reportRows } from "../lib/report.js";
import BarList from "./BarList.jsx";

const TOPIC_COLUMNS = [
  { key: "topic", label: "Topic", render: (r) => r.label },
  { key: "n", label: "Answers", num: true, render: (r) => r.row.n },
  { key: "correct", label: "Verified correct", num: true, render: (r) => r.row.verified_correct },
  { key: "errors", label: "Errors found", num: true, render: (r) => r.row.errors_found },
  { key: "unverified", label: "Not verified", num: true, render: (r) => r.row.unverified },
  { key: "rate", label: "Wrong among verified", num: true, render: (r) => rateText(r.row.error_rate) },
];

const CATEGORY_COLUMNS = [
  { key: "label", label: "Kind of mistake", render: (r) => r.label },
  { key: "count", label: "Answers", num: true, render: (r) => r.row.count },
  { key: "share", label: "Share of mistakes", num: true, render: (r) => pct(r.row.share_of_errors) },
  { key: "topics", label: "Topics", render: (r) => Object.entries(r.row.topics).map(([t, n]) => `${t} (${n})`).join(", ") },
];

function Tile({ label, value, note }) {
  return (
    <div className="tile">
      <span className="tile-label">{label}</span>
      <span className="tile-value">{value}</span>
      {note && <span className="muted small">{note}</span>}
    </div>
  );
}

function GroupTable({ title, rows, nameLabel }) {
  if (!rows.length) return null;
  return (
    <section className="card" aria-label={title}>
      <h3>{title}</h3>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th scope="col">{nameLabel}</th>
              <th scope="col" className="num">Answers</th>
              <th scope="col" className="num">Errors found</th>
              <th scope="col" className="num">Blocked</th>
              <th scope="col" className="num">Sent to review</th>
              <th scope="col" className="num">Wrong among verified</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((g) => (
              <tr key={g.name}>
                <td>{g.name}</td>
                <td className="num">{g.n}</td>
                <td className="num">{g.errors_found}</td>
                <td className="num">{g.blocked}</td>
                <td className="num">{g.sent_to_review}</td>
                <td className="num">{rateText(g.error_rate)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

export default function ClassReport({ history, maxItems = 500, onOpen }) {
  const [text, setText] = useState("");
  const [state, setState] = useState({ report: null, items: [] });
  const [errors, setErrors] = useState([]);
  const [loading, setLoading] = useState(false);
  const [category, setCategory] = useState(null);
  const fileRef = useRef(null);
  const parsed = parseBatchInput(text);

  const run = async (items) => {
    setErrors([]);
    setCategory(null);
    if (!items.length) return;
    if (items.length > maxItems) {
      setErrors([`A report takes at most ${maxItems} answers; this input has ${items.length}.`]);
      return;
    }
    setLoading(true);
    try {
      setState({ report: await classReport(items), items });
    } catch (err) {
      setErrors([err.message]);
    } finally {
      setLoading(false);
    }
  };

  const onFile = async (e) => {
    const file = e.target.files?.[0];
    if (file) setText(await file.text());
  };

  const { report, items } = state;
  const o = report?.overview;
  const selectedCategory = report?.categories.find((c) => c.code === category);
  const open = (index) => onOpen?.(items[index], report.results[index].result);

  return (
    <div className="report">
      <section className="card form" aria-label="Class report input">
        <p className="muted">
          See where the tutor goes wrong across a class. Paste or upload CSV with <code>question</code> and <code>model_answer</code>,
          and optionally <code>student</code>, <code>group</code> (an assignment or week), <code>student_level</code> and <code>id</code>.
          Nothing is stored on the server.
        </p>
        <label className="field">
          <span className="field-label">Class answers</span>
          <textarea rows={7} className="mono" value={text} onChange={(e) => setText(e.target.value)} placeholder={SAMPLE_CLASS} />
        </label>
        <div className="form-row">
          <div className="row-gap">
            <input ref={fileRef} type="file" accept=".csv,.jsonl,.json,.txt" onChange={onFile} hidden />
            <button type="button" className="btn btn-ghost" onClick={() => fileRef.current?.click()}>
              Upload file
            </button>
            <button type="button" className="btn btn-ghost" onClick={() => setText(SAMPLE_CLASS)}>
              Use sample class
            </button>
            <button type="button" className="btn btn-ghost" disabled={!history.length || loading} onClick={() => run(itemsFromHistory(history))}>
              Report on my history ({history.length})
            </button>
            <span className="muted small">{parsed.items.length} rows ready</span>
          </div>
          <button type="button" className="btn btn-primary" disabled={!parsed.items.length || loading} onClick={() => run(parsed.items)}>
            {loading ? "Building report…" : "Build report"}
          </button>
        </div>
        {(errors.length > 0 || parsed.errors.length > 0) && (
          <ul className="error" role="alert">
            {[...new Set([...parsed.errors, ...errors])].slice(0, 8).map((e) => (
              <li key={e}>{e}</li>
            ))}
          </ul>
        )}
      </section>

      {report && (
        <div className={loading ? "report-body is-stale" : "report-body"} aria-busy={loading}>
          <div className="report-head">
            <h2>Class report</h2>
            <div className="row-gap">
              <button type="button" className="btn btn-ghost small"
                onClick={() => { const rows = reportRows(report, items); download("class-report.csv", toCSV(rows, Object.keys(rows[0])), "text/csv"); }}>
                Export answers (CSV)
              </button>
              <button type="button" className="btn btn-ghost small"
                onClick={() => download("class-report.json", JSON.stringify({ ...report, results: undefined }, null, 2), "application/json")}>
                Export summary (JSON)
              </button>
            </div>
          </div>

          <div className="tiles">
            <div className="tile tile-hero">
              <span className="tile-label">Tutor answers with a mistake found</span>
              <span className="hero-value">{o.errors_found}</span>
              <span className="muted small">
                of {o.n} answers to {o.n_questions} questions
              </span>
            </div>
            <Tile label="Verified correct" value={o.verified_correct} />
            <Tile label="Right answer, invalid reasoning" value={o.right_answer_wrong_reasoning} note="counted in mistakes" />
            <Tile label="Not verified" value={o.unverified} note="sent to review" />
            <Tile label="Blocked before students saw them" value={o.blocked} />
          </div>

          <div className="viz-grid">
            <BarList
              title="Kinds of mistake"
              caption="Answers with each kind of mistake. Select one to see examples."
              valueLabel="answers"
              rows={report.categories.map((c) => ({
                key: c.code,
                label: c.label,
                value: c.count,
                row: c,
                details: [["Share of mistakes", pct(c.share_of_errors)], ...Object.entries(c.topics).slice(0, 3)],
              }))}
              columns={CATEGORY_COLUMNS}
              onSelect={setCategory}
              selected={category}
            />
            <BarList
              title="Mistakes by topic"
              caption="Answers with a mistake found, per topic."
              valueLabel="with a mistake"
              rows={report.topics.map((t) => ({
                key: t.topic,
                label: t.topic,
                value: t.errors_found,
                row: t,
                details: [
                  ["Answers", t.n],
                  ["Verified correct", t.verified_correct],
                  ["Not verified", t.unverified],
                  ["Wrong among verified", rateText(t.error_rate)],
                ],
              }))}
              columns={TOPIC_COLUMNS}
            />
          </div>

          {selectedCategory && (
            <section className="card" aria-live="polite" aria-label={`Examples: ${selectedCategory.label}`}>
              <h3>{selectedCategory.label}</h3>
              <p className="muted">{selectedCategory.explanation}</p>
              <ul className="cat-examples">
                {selectedCategory.examples.map((e) => (
                  <li key={e.index}>
                    <button type="button" className="link" onClick={() => open(e.index)}>
                      {e.student ? `${e.student}: ` : ""}
                      {e.question}
                    </button>
                    <span className="muted small">{e.message}</span>
                  </li>
                ))}
              </ul>
            </section>
          )}

          <GroupTable title="By student" nameLabel="Student" rows={report.students} />
          <GroupTable title="By assignment" nameLabel="Group" rows={report.groups} />

          {report.review_queue.length > 0 && (
            <section className="card" aria-label="Review first">
              <h3>Review first</h3>
              <p className="muted small">Answers the verifiers could not decide, likeliest to be wrong first.</p>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th scope="col">Student</th>
                      <th scope="col">Question</th>
                      <th scope="col" className="num">Risk</th>
                      <th scope="col">Action</th>
                    </tr>
                  </thead>
                  <tbody>
                    {report.review_queue.map((q) => {
                      const a = ACTIONS[q.action];
                      return (
                        <tr key={q.index}>
                          <td>{q.student || "–"}</td>
                          <td>
                            <button type="button" className="link" onClick={() => open(q.index)} title={VERDICTS[q.verdict]}>
                              {q.question}
                            </button>
                          </td>
                          <td className="num">{pct(q.risk)}</td>
                          <td>
                            <span className={`pill tone-${a.tone}`}>
                              <span aria-hidden="true">{a.icon}</span> {a.label}
                            </span>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </section>
          )}
        </div>
      )}
    </div>
  );
}
