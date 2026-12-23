import { useEffect, useRef, useState } from "react";
import { outcomeOf } from "../lib/check.js";
import { VERDICTS, pct } from "../lib/format.js";
import { SCREENS } from "../lib/screens.js";
import { Icon, LinkButton, Maths } from "./ui.jsx";

const DOCS = { href: "/docs", target: "_blank", rel: "noreferrer" };

function RecentChecks({ history, onSelect, onClear, onExport }) {
  return (
    <section className="hg-recent" aria-label="Recent checks">
      <h2>Recent checks</h2>
      {history.length === 0 ? (
        <p className="hg-quiet empty">No recent checks. Each answer you check will be listed here, and kept in this browser.</p>
      ) : (
        <ul>
          {history.map((h) => {
            const outcome = outcomeOf(h.result);
            return (
              <li key={h.id} className={`is-${outcome}`}>
                <button type="button" onClick={() => onSelect(h)}>
                  <Icon kind={outcome} />
                  <span>
                    <span className="outcome">{VERDICTS[h.result.verdict]}</span>
                    <span className="q">
                      <Maths src={h.input.question} />
                    </span>
                  </span>
                  <span className="risk">
                    <span className="hg-sr">Risk </span>
                    {pct(h.result.risk)}
                  </span>
                </button>
              </li>
            );
          })}
        </ul>
      )}
      <div className="hg-bar actions">
        {history.length > 0 && (
          <>
            <LinkButton onClick={() => onExport("csv")}>Export CSV</LinkButton>
            <LinkButton onClick={() => onExport("json")}>Export JSON</LinkButton>
            <LinkButton onClick={onClear}>Clear</LinkButton>
          </>
        )}
        <a className="hg-link docs2" {...DOCS}>
          API docs
        </a>
      </div>
    </section>
  );
}

/** online: true, false, or null while the first health check is running. */
export default function Header({ current, online, version, history, onSelect, onClear, onExport }) {
  const [open, setOpen] = useState(false);
  const ref = useRef(null);
  const toggle = useRef(null);

  useEffect(() => {
    if (!open) return undefined;
    const outside = (e) => !ref.current?.contains(e.target) && setOpen(false);
    const escape = (e) => {
      if (e.key !== "Escape") return;
      setOpen(false);
      toggle.current?.focus();
    };
    document.addEventListener("pointerdown", outside);
    document.addEventListener("keydown", escape);
    return () => {
      document.removeEventListener("pointerdown", outside);
      document.removeEventListener("keydown", escape);
    };
  }, [open]);

  const [long, short] = online === null ? ["Connecting", "Connecting"] : online ? ["API online", "Online"] : ["API offline", "Offline"];
  return (
    <header className="hg-head" ref={ref}>
      <a className="hg-brand" href="#check">
        Hallucination Guard
      </a>
      <nav className="hg-nav" aria-label="Main">
        {SCREENS.map(([id, name, brief]) => (
          <a key={id} href={`#${id}`} aria-current={id === current ? "page" : undefined}>
            <span className="hg-long">{name}</span>
            <span className="hg-short">{brief}</span>
          </a>
        ))}
      </nav>
      <div className="hg-tools">
        <button ref={toggle} type="button" className="hg-link plain" aria-expanded={open} onClick={() => setOpen(!open)}>
          <span>
            Recent<span className="hg-long"> checks</span>
          </span>
        </button>
        <a className="docs" {...DOCS}>
          API docs
        </a>
        <span className={`hg-status${online === false ? " is-off" : ""}`} role="status" title={version ? `Version ${version}` : undefined}>
          <Icon kind={online === null ? "pending" : online ? "online" : "offline"} />
          <span>
            <span className="hg-long">{long}</span>
            <span className="hg-short">{short}</span>
          </span>
        </span>
      </div>
      {open && (
        <RecentChecks
          history={history}
          onClear={onClear}
          onExport={onExport}
          onSelect={(h) => {
            setOpen(false);
            onSelect(h);
          }}
        />
      )}
    </header>
  );
}
