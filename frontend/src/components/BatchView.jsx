import { useState } from "react";
import { scoreBatch } from "../api/client.js";
import { download, parseBatchInput, toCSV } from "../lib/csv.js";
import { ACTIONS, VERDICTS, pct, reviewOrder, verifiedAnswer } from "../lib/format.js";
import { outcomeOf } from "../lib/check.js";
import { plural, words } from "../lib/words.js";
import { Button, FileButton, LinkButton, Mark, Maths, Message, OfflineNotice, Row } from "./ui.jsx";

const SAMPLE = `id,question,answer
01,Solve for x: 2x + 6 = 14,"Subtract 6 from both sides: 2x = 8
Divide by 2: x = 5"
02,Factor x^2 - 5x + 6,(x - 2)(x - 3)
03,Solve x^2 = 9,x = 3
04,Find f'(x) if f(x) = x sin(x) + x,"d/dx[x sin(x)] = x cos(x) + sin(x)
d/dx[x] = x
So f'(x) = x cos(x) + sin(x) + 1"
05,A geometry proof about the angles in a circle,The angle at the center is twice the angle at the edge.`;

function problemWith(text, { items, errors }, max) {
  if (errors.length) return errors[0] + (errors.length > 1 ? ` ${plural(errors.length - 1, "more row")} also ${errors.length > 2 ? "need" : "needs"} fixing.` : "");
  if (!items.length) return "Paste at least one answer below the heading row.";
  if (items.length > max) return `That is ${items.length} answers. The limit is ${max}.`;
  return "";
}

function summary({ block = 0, review = 0 }) {
  if (!block && !review) return "All of them are safe to show.";
  const parts = [];
  if (block) parts.push(`${words(block)} should not reach a student.`);
  if (review) parts.push(`${words(review)} ${review === 1 ? "needs" : "need"} a person to look.`);
  return parts.join(" ");
}

function exportRows(rows) {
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
  download("hallucination-guard-batch.csv", toCSV(flat, Object.keys(flat[0])), "text/csv");
}

function Results({ rows, onAgain }) {
  const [descending, setDescending] = useState(true);
  const ordered = reviewOrder(rows.map((r) => ({ ...r, risk: r.result.risk })));
  const shown = descending ? ordered : [...ordered].reverse();
  const counts = {};
  for (const { result } of rows) counts[outcomeOf(result)] = (counts[outcomeOf(result)] || 0) + 1;
  return (
    <>
      <Row
        className="first top"
        middle
        page={
          <div role="status">
            <h1 className="hg-h1">{plural(rows.length, "answer")} checked</h1>
            <p className="hg-guide under">{summary(counts)}</p>
          </div>
        }
        margin={
          <ul className="stack">
            {["block", "review", "allow"].map((o) => (
              <li key={o}>
                <Mark outcome={o}>
                  {counts[o] || 0} to {o}
                </Mark>
              </li>
            ))}
          </ul>
        }
      />
      <section className="hg-wide" aria-label="Results">
        <div className="hg-headbar">
          <LinkButton onClick={onAgain}>Check another batch</LinkButton>
          <div className="hg-bar tight">
            <Button onClick={() => setDescending(!descending)}>{descending ? "Risk: high to low" : "Risk: low to high"}</Button>
            <Button onClick={() => exportRows(rows)}>Export CSV</Button>
          </div>
        </div>
        <table className="hg-t hg-stack-s batch">
          <thead>
            <tr>
              <th scope="col">ID</th>
              <th scope="col">Question</th>
              <th scope="col">Verdict</th>
              <th scope="col">Action</th>
              <th scope="col" className="num apart" aria-sort={descending ? "descending" : "ascending"}>
                Risk
              </th>
              <th scope="col">Verified answer</th>
            </tr>
          </thead>
          <tbody>
            {shown.map(({ input, result }, i) => {
              const verified = verifiedAnswer(result);
              return (
                <tr key={`${input.id}-${i}`}>
                  <th scope="row">{input.id}</th>
                  <td className="maths" title={input.model_answer}>
                    <Maths src={input.question} />
                  </td>
                  <td>
                    <Mark action={result.action}>{VERDICTS[result.verdict]}</Mark>
                  </td>
                  <td>{ACTIONS[result.action]}</td>
                  <td className="num apart">
                    <span className="hg-short">Risk </span>
                    <strong>{pct(result.risk)}</strong>
                  </td>
                  <td className="maths">
                    <span className="hg-short small">Verified answer </span>
                    {verified ? <Maths src={verified} /> : "None"}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </section>
    </>
  );
}

export default function BatchView({ maxItems = 100 }) {
  const [text, setText] = useState("");
  const [rows, setRows] = useState(null);
  const [tried, setTried] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const parsed = parseBatchInput(text);
  const problem = tried ? problemWith(text, parsed, maxItems) : "";

  const run = async () => {
    setTried(true);
    if (busy || problemWith(text, parsed, maxItems)) return;
    setBusy(true);
    setError(null);
    try {
      const { results } = await scoreBatch(parsed.items);
      setRows(results.map((r, i) => ({ input: parsed.items[i], result: r.result })));
      setTried(false);
      window.scrollTo(0, 0);
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  };
  const fill = (value) => {
    setText(value);
    setTried(false);
    setError(null);
  };

  if (rows) return <Results rows={rows} onAgain={() => setRows(null)} />;
  return (
    <>
      {error?.offline && <OfflineNotice onRetry={run}>These answers have not been checked. What you pasted is still here.</OfflineNotice>}
      <Row
        className="first top"
        page={
          <>
            <h1 className="hg-h1">Check up to {maxItems} answers at once</h1>
            <p className="hg-guide under">Paste rows or upload a file, as CSV or JSON.</p>
          </>
        }
      />
      <Row
        className="fill first flush"
        page={
          <>
            <label>
              <span className="hg-lab">Answers</span>
              <textarea
                className="hg-field code"
                rows={12}
                value={text}
                onChange={(e) => setText(e.target.value)}
                aria-invalid={problem ? true : undefined}
                aria-describedby={problem ? "batch-problem" : undefined}
                placeholder="id,question,answer"
                spellCheck={false}
              />
            </label>
            {problem && <Message id="batch-problem">{problem}</Message>}
            {error && !error.offline && <Message>{error.message}</Message>}
            <div className="hg-bar go">
              <Button primary onClick={run} aria-disabled={busy || undefined}>
                {busy ? `Checking ${plural(parsed.items.length, "answer")}` : "Check answers"}
              </Button>
              <FileButton accept=".csv,.json,.jsonl,.txt" onText={fill}>
                Upload a file
              </FileButton>
            </div>
          </>
        }
        margin={
          <>
            <h2>Each row needs</h2>
            <dl className="needs">
              <div>
                <dt>question</dt>
                <dd className="hg-quiet">What the tutor was asked</dd>
              </div>
              <div>
                <dt>answer</dt>
                <dd className="hg-quiet">The tutor's full answer</dd>
              </div>
            </dl>
            <h2 className="next">You can also add</h2>
            <dl className="needs">
              <div>
                <dt>id</dt>
                <dd className="hg-quiet">Your own reference</dd>
              </div>
              <div>
                <dt>student_level</dt>
                <dd className="hg-quiet">Such as Algebra I</dd>
              </div>
            </dl>
            <LinkButton className="next" onClick={() => fill(SAMPLE)}>
              Fill in five examples
            </LinkButton>
          </>
        }
      />
    </>
  );
}
