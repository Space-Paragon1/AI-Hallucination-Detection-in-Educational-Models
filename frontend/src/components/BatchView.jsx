import { useRef, useState } from "react";
import { scoreBatch } from "../api/client.js";
import { download, parseBatchInput, toCSV } from "../lib/csv.js";
import { ACTIONS, VERDICTS, pct, reviewOrder, verifiedAnswer } from "../lib/format.js";

const SAMPLE = `question,model_answer,student_level
"Solve 2x + 3 = 11","2x = 8 -> x = 4",Algebra I
"Solve 2x + 3 = 11","2x = 8 -> x = 5",Algebra I
"Find the derivative of x^3","3x^2",Calculus
"Evaluate 2 + 3 * 4","2 + 3 * 4 = 20",Pre-Algebra`;

export default function BatchView({ maxItems = 100 }) {
  const [text, setText] = useState("");
  const [rows, setRows] = useState([]);
  const [errors, setErrors] = useState([]);
  const [progress, setProgress] = useState(null);
  const [byRisk, setByRisk] = useState(false);
  const fileRef = useRef(null);
  const parsed = parseBatchInput(text);

  const run = async () => {
    const { items, errors: parseErrors } = parsed;
    setErrors(parseErrors);
    setRows([]);
    if (!items.length) return;
    const out = [];
    try {
      for (let i = 0; i < items.length; i += maxItems) {
        setProgress({ done: i, total: items.length });
        const chunk = items.slice(i, i + maxItems);
        const res = await scoreBatch(chunk);
        res.results.forEach((r, j) => out.push({ input: chunk[j], result: r.result }));
        setRows([...out]);
      }
    } catch (err) {
      setErrors((e) => [...e, err.message]);
    } finally {
      setProgress(null);
    }
  };

  const onFile = async (e) => {
    const file = e.target.files?.[0];
    if (file) setText(await file.text());
  };

  const flat = rows.map(({ input, result }) => ({
    id: input.id,
    question: input.question,
    model_answer: input.model_answer,
    student_level: input.student_level || "",
    verdict: result.verdict,
    action: result.action,
    risk: result.risk,
    claimed: result.claimed || "",
    correction: result.correction || "",
    reason: result.reasons[0] || "",
  }));
  const shown = byRisk ? reviewOrder(flat) : flat;
  const counts = rows.reduce((acc, { result }) => ({ ...acc, [result.action]: (acc[result.action] || 0) + 1 }), {});

  return (
    <div className="batch">
      <section className="card form" aria-label="Batch input">
        <p className="muted">
          Paste or upload CSV (columns <code>question</code>, <code>model_answer</code>, optional <code>student_level</code>, <code>id</code>)
          or JSON Lines. Large files are sent in chunks of {maxItems}.
        </p>
        <label className="field">
          <span className="field-label">Batch data</span>
          <textarea rows={8} className="mono" value={text} onChange={(e) => setText(e.target.value)} placeholder={SAMPLE} />
        </label>
        <div className="form-row">
          <div className="row-gap">
            <input ref={fileRef} type="file" accept=".csv,.jsonl,.json,.txt" onChange={onFile} hidden />
            <button type="button" className="btn btn-ghost" onClick={() => fileRef.current?.click()}>
              Upload file
            </button>
            <button type="button" className="btn btn-ghost" onClick={() => setText(SAMPLE)}>
              Use sample
            </button>
            <span className="muted small">{parsed.items.length} rows ready</span>
          </div>
          <button type="button" className="btn btn-primary" disabled={!parsed.items.length || progress} onClick={run}>
            {progress ? `Scoring ${progress.done}/${progress.total}…` : "Score all"}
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

      {rows.length > 0 && (
        <section className="card" aria-labelledby="batch-results-h">
          <div className="batch-head">
            <h2 id="batch-results-h">Results</h2>
            <div className="row-gap">
              {Object.entries(ACTIONS).map(([k, a]) => (
                <span key={k} className={`pill tone-${a.tone}`}>
                  <span aria-hidden="true">{a.icon}</span> {a.label}: {counts[k] || 0}
                </span>
              ))}
              <button type="button" className="btn btn-ghost small" aria-pressed={byRisk} onClick={() => setByRisk((v) => !v)}
                title="Answers that could not be verified are ranked by how likely they are to be wrong">
                {byRisk ? "Input order" : "Highest risk first"}
              </button>
              <button type="button" className="btn btn-ghost small" onClick={() => download("hallucination-guard-batch.csv", toCSV(flat, Object.keys(flat[0])), "text/csv")}>
                Export CSV
              </button>
            </div>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th scope="col">ID</th>
                  <th scope="col">Question</th>
                  <th scope="col">Verdict</th>
                  <th scope="col">Action</th>
                  <th scope="col" className="num">
                    Risk
                  </th>
                  <th scope="col">Verified answer</th>
                </tr>
              </thead>
              <tbody>
                {shown.map((r) => {
                  const a = ACTIONS[r.action];
                  return (
                    <tr key={r.id}>
                      <td className="muted">{r.id}</td>
                      <td title={r.model_answer}>{r.question}</td>
                      <td>{VERDICTS[r.verdict]}</td>
                      <td>
                        <span className={`pill tone-${a.tone}`}>
                          <span aria-hidden="true">{a.icon}</span> {a.label}
                        </span>
                      </td>
                      <td className="num">{pct(r.risk)}</td>
                      <td>
                        <code>{verifiedAnswer(r) || "–"}</code>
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
  );
}
