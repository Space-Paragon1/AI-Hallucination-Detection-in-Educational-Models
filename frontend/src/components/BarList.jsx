import { useId, useState } from "react";
import { barShares } from "../lib/report.js";

/**
 * A ranked horizontal bar chart for one series (one hue, no legend), with a table view.
 *
 * rows: [{ key, label, value, details: [[name, value], ...] }]. The bar's end label is the one value;
 * everything else is in the tooltip (hover and keyboard focus) and in the table view, so nothing is
 * reachable by hover only. Clicking a bar calls onSelect(key) when given.
 */
export default function BarList({ title, caption, rows, valueLabel, columns, onSelect, selected }) {
  const [view, setView] = useState("chart");
  const id = useId();
  const shares = barShares(rows.map((r) => r.value));

  return (
    <section className="card viz" aria-labelledby={`${id}-h`}>
      <div className="viz-head">
        <div>
          <h3 id={`${id}-h`}>{title}</h3>
          {caption && <p className="muted small">{caption}</p>}
        </div>
        <div className="segmented" role="group" aria-label={`${title}: view`}>
          {["chart", "table"].map((v) => (
            <button key={v} type="button" className="btn btn-ghost small" aria-pressed={view === v} onClick={() => setView(v)}>
              {v === "chart" ? "Chart" : "Table"}
            </button>
          ))}
        </div>
      </div>

      {rows.length === 0 ? (
        <p className="muted">Nothing to show.</p>
      ) : view === "chart" ? (
        <ul className="bars" aria-label={title}>
          {rows.map((r, i) => {
            const tipId = `${id}-tip-${i}`;
            const Tag = onSelect ? "button" : "div";
            return (
              <li key={r.key} className="bar-row">
                <Tag
                  type={onSelect ? "button" : undefined}
                  className={`bar-hit${selected === r.key ? " is-selected" : ""}`}
                  tabIndex={onSelect ? undefined : 0}
                  aria-describedby={tipId}
                  aria-pressed={onSelect ? selected === r.key : undefined}
                  onClick={onSelect ? () => onSelect(selected === r.key ? null : r.key) : undefined}
                >
                  <span className="bar-label">{r.label}</span>
                  <span className="bar-track">
                    <span className="bar" style={{ width: r.value > 0 ? `max(4px, calc(${shares[i]} * (100% - 3rem)))` : 0 }} />
                    <span className="bar-value">{r.value}</span>
                  </span>
                </Tag>
                <div role="tooltip" id={tipId} className="bar-tip">
                  <span>
                    <strong>{r.value}</strong> <span className="muted">{valueLabel}</span>
                  </span>
                  <span className="bar-tip-name">{r.label}</span>
                  {r.details?.map(([k, v]) => (
                    <span key={k} className="bar-tip-row">
                      <span className="muted">{k}</span> <strong>{v}</strong>
                    </span>
                  ))}
                </div>
              </li>
            );
          })}
        </ul>
      ) : (
        <div className="table-wrap">
          <table>
            <caption className="sr-only">{title}</caption>
            <thead>
              <tr>
                {columns.map((c) => (
                  <th key={c.key} scope="col" className={c.num ? "num" : undefined}>
                    {c.label}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.key}>
                  {columns.map((c) => (
                    <td key={c.key} className={c.num ? "num" : undefined}>
                      {c.render(r)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
