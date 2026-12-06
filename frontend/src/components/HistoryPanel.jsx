import { ACTIONS, pct } from "../lib/format.js";

export default function HistoryPanel({ history, activeId, onSelect, onClear, onExport }) {
  return (
    <aside className="history" aria-label="History">
      <div className="history-head">
        <h2>History</h2>
        <span className="muted small">{history.length}</span>
      </div>
      {history.length === 0 ? (
        <p className="muted small">Checked answers appear here and are kept in this browser.</p>
      ) : (
        <>
          <ul className="history-list">
            {history.map((h) => {
              const a = ACTIONS[h.result.action];
              return (
                <li key={h.id}>
                  <button
                    type="button"
                    className={`history-item${h.id === activeId ? " active" : ""}`}
                    onClick={() => onSelect(h)}
                    aria-current={h.id === activeId ? "true" : undefined}
                  >
                    <span className={`dot tone-${a.tone}`} aria-hidden="true" />
                    <span className="history-text">
                      <span className="history-q">{h.input.question}</span>
                      <span className="muted small">
                        {a.label} · {pct(h.result.risk)}
                      </span>
                    </span>
                  </button>
                </li>
              );
            })}
          </ul>
          <div className="history-actions">
            <button type="button" className="btn btn-ghost small" onClick={() => onExport("csv")}>
              Export CSV
            </button>
            <button type="button" className="btn btn-ghost small" onClick={() => onExport("json")}>
              JSON
            </button>
            <button type="button" className="btn btn-ghost small" onClick={onClear}>
              Clear
            </button>
          </div>
        </>
      )}
    </aside>
  );
}
