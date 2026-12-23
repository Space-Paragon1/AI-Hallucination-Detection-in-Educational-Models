// The parts every screen is built from: maths, icons, the page with its ruled margin, and controls.
// Styles are in hg.css (the design, unchanged) and app.css (what the app needed on top).
import { Fragment, useId } from "react";
import { OUTCOME } from "../lib/check.js";
import { parseMaths, segment, spoken } from "../lib/maths.js";

/* ---------- Maths ---------- */

function Nodes({ nodes }) {
  return nodes.map((node, i) => (
    <Fragment key={i}>
      <Node node={node} />
    </Fragment>
  ));
}

const RADICAL = "M0.5 12.5l2-1.2L5.5 19.5 9.6 0.4";

function Node({ node }) {
  switch (node.t) {
    case "var":
      return <i>{node.v}</i>;
    case "fn":
      return <span className="f">{node.v}</span>;
    case "word":
      return <span className="o">{node.v}</span>;
    case "op":
      return <span className={node.unary ? "u1" : "o"}>{node.v}</span>;
    case "comma":
      return ", ";
    case "slash":
      return "/";
    case "sup":
      return (
        <sup>
          <Nodes nodes={node.c} />
        </sup>
      );
    case "sub":
      return (
        <sub>
          <Nodes nodes={node.c} />
        </sub>
      );
    case "seq":
      return <Nodes nodes={node.c} />;
    case "group":
      return (
        <>
          {node.open}
          <Nodes nodes={node.c} />
          {node.close}
        </>
      );
    case "frac":
      return (
        <span className="frac">
          <span>
            <Nodes nodes={node.n} />
          </span>
          <span>
            <Nodes nodes={node.d} />
          </span>
        </span>
      );
    case "root":
      return (
        <>
          {node.index && (
            <sup className="index">
              <Nodes nodes={node.index} />
            </sup>
          )}
          <span className="root">
            <svg viewBox="0 0 10 20" preserveAspectRatio="none" aria-hidden="true">
              <path d={RADICAL} fill="none" stroke="currentColor" strokeWidth="1.3" vectorEffect="non-scaling-stroke" />
            </svg>
            <span>
              <Nodes nodes={node.c} />
            </span>
          </span>
        </>
      );
    case "matrix":
      return (
        <span className={`matrix ${node.open === "[" ? "square" : node.open === "|" ? "bars" : "round"}`}>
          {node.rows.map((row, r) => (
            <span key={r} className="r">
              {row.map((cell, c) => (
                <span key={c}>
                  <Nodes nodes={cell} />
                </span>
              ))}
            </span>
          ))}
        </span>
      );
    default:
      return node.v;
  }
}

/** One piece of maths, given as source. LaTeX we cannot typeset is shown as typed. */
export function Formula({ src }) {
  const nodes = parseMaths(src);
  if (!nodes) return <code className="raw">{src}</code>;
  return (
    <span className="mx" role="math" aria-label={spoken(src)}>
      <Nodes nodes={nodes} />
    </span>
  );
}

/** Text that may contain maths, as tutors and the API write it. */
export function Maths({ src }) {
  return segment(src).map((s, i) => (s.type === "maths" ? <Formula key={i} src={s.src} /> : <Fragment key={i}>{s.src}</Fragment>));
}

/* ---------- Icon ---------- */

const RING = "M12 3a9 9 0 1 1 0 18a9 9 0 1 1 0-18";
const ICONS = {
  allow: { line: "M3.5 13l5.8 5.8L20.5 6", w: 3.4 },
  block: { shape: "M4 1h16a3 3 0 0 1 3 3v16a3 3 0 0 1-3 3H4a3 3 0 0 1-3-3V4a3 3 0 0 1 3-3z", cut: "M7.6 7.6l8.8 8.8M16.4 7.6l-8.8 8.8" },
  review: { shape: "M12 .5a11.5 11.5 0 1 1 0 23a11.5 11.5 0 1 1 0-23", cut: "M8.8 9.2a3.3 3.3 0 1 1 4.9 2.9c-1.1.6-1.7 1.2-1.7 2.3M12 18v.01" },
  none: { line: RING, w: 2, dash: "3 3.28" },
  pending: { line: "M12 3a9 9 0 1 1-9 9", w: 2.6, cls: "hg-pend" },
  possible: { line: `${RING}M12 7.5v5.5M12 16.5v.01`, w: 2.4 },
  stopped: { line: `${RING}M5.8 18.2L18.2 5.8`, w: 2 },
  online: { line: "M12 7a5 5 0 1 1 0 10a5 5 0 1 1 0-10M12 10.5a1.5 1.5 0 1 1 0 3a1.5 1.5 0 1 1 0-3", w: 3 },
  offline: { line: `${RING}M5.8 5.8l12.4 12.4`, w: 2.4 },
  warning: { line: "M12 3.5L22 20.5H2zM12 10v4.5M12 17.5v.01", w: 2.2 },
};

export function Icon({ kind }) {
  const m = ICONS[kind];
  return (
    <svg className="hg-icon" viewBox="0 0 24 24" aria-hidden="true">
      {m.shape && <path d={m.shape} fill="currentColor" />}
      {m.cut && <path d={m.cut} fill="none" stroke="var(--ground)" strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round" />}
      {m.line && (
        <path className={m.cls} d={m.line} fill="none" stroke="currentColor" strokeWidth={m.w} strokeDasharray={m.dash} strokeLinecap={m.dash ? "butt" : "round"} strokeLinejoin="round" />
      )}
    </svg>
  );
}

/* ---------- Page and margin ---------- */

export function Row({ as: Tag = "div", className = "", page, margin, middle = false, ...rest }) {
  return (
    <Tag className={`hg-row ${className}`} {...rest}>
      <div className="p">{page}</div>
      <div className={middle ? "m mid" : "m"}>{margin}</div>
    </Tag>
  );
}

/** Carries the page and its rule down to the foot of the window. */
export const Blank = ({ ruled = true }) => (
  <div className={`hg-row blank first${ruled ? "" : " unruled"}`} aria-hidden="true">
    <div className="p" />
    <div className="m" />
  </div>
);

/** outcome: "allow" | "review" | "block", or null before there is one. */
export function Verdict({ outcome, icon = outcome, title, titleRef, children }) {
  return (
    <>
      <div className={`hg-verdict${outcome ? ` is-${outcome}` : ""}${title.length > 24 ? " long" : ""}`}>
        {icon && <Icon kind={icon} />}
        <h1 ref={titleRef} tabIndex={-1}>
          {title}
        </h1>
      </div>
      <p className="hg-guide">{children}</p>
    </>
  );
}

export function QuestionRow({ question, children }) {
  return (
    <Row
      as="section"
      className="slim"
      aria-label="Question"
      middle
      page={
        <div className="hg-line">
          <div className="n">Question</div>
          <h2 className="b question">
            <Maths src={question} />
          </h2>
        </div>
      }
      margin={children && <div className="hg-bar">{children}</div>}
    />
  );
}

// Row classes and icon for each state a step can be in.
const STATUS = {
  verified: ["step is-allow", "allow"],
  failed: ["step is-block", "block"],
  possible: ["maybe", "possible"],
  none: ["step is-none", "none"],
  pending: ["step is-none", "pending"],
  stopped: ["step is-none", "stopped"],
};

/** The tutor's line: words above, maths below, or both in one line. */
export function Work({ parts, size = "", failed = false, caret = false }) {
  const mark = caret && <span className="hg-caret" aria-hidden="true" />;
  return (
    <>
      {parts.note && (
        <div className="hg-note">
          <Maths src={parts.note} />
          {!parts.maths && mark}
        </div>
      )}
      {(parts.maths || parts.text) && (
        <div className={`hg-work ${parts.text ? "mixed" : size}`}>
          <span className="u">
            {parts.maths ? <Formula src={parts.maths} /> : <Maths src={parts.text} />}
            {mark}
          </span>
          {failed && <span className="lead" aria-hidden="true" />}
        </div>
      )}
      {!parts.note && !parts.maths && !parts.text && mark}
    </>
  );
}

/** One step with its mark in the margin. `row` comes from lib/check.js. */
export function Step({ row, size, compact = false, className = "", children }) {
  const [tone, icon] = STATUS[row.status];
  const failed = row.status === "failed";
  return (
    <Row
      as="li"
      middle
      className={`${tone}${compact && !failed ? " compact" : ""} ${className}`}
      page={
        <div className="hg-line">
          <div className="n">{row.label}</div>
          <div className="b">
            <Work parts={row.parts} size={size} failed={failed} />
          </div>
        </div>
      }
      margin={
        <>
          <div className="hg-mark">
            <Icon kind={icon} />
            <span>{row.word}</span>
          </div>
          {row.why && (
            <p className={`hg-why${row.why.length > 90 ? " sm" : ""}`}>
              <Maths src={row.why} />
            </p>
          )}
          {row.detail && (
            <p className="hg-label">
              <Maths src={row.detail} />
            </p>
          )}
          {row.notes?.map((note) => (
            <p key={note} className="hg-label">
              <Maths src={note} />
            </p>
          ))}
          {children}
        </>
      }
    />
  );
}

/** An outcome with its icon and words, never colour alone. */
export function Mark({ action, outcome = OUTCOME[action], children }) {
  return (
    <span className={`hg-mark is-${outcome}`}>
      <Icon kind={outcome} />
      <span>{children}</span>
    </span>
  );
}

/* ---------- Controls ---------- */

export const Button = ({ primary, className = "", ...p }) => <button type="button" className={`hg-btn${primary ? " primary" : ""} ${className}`} {...p} />;
export const LinkButton = ({ className = "", ...p }) => <button type="button" className={`hg-link ${className}`} {...p} />;

export function Switch({ checked, onChange, children }) {
  return (
    <button type="button" role="switch" aria-checked={checked} className="hg-switch" onClick={() => onChange(!checked)}>
      <span className="track" aria-hidden="true" />
      <span>{children}</span>
    </button>
  );
}

/** options: [[value, label], ...] */
export function Segmented({ label, options, value, onChange }) {
  return (
    <div className="hg-seg" role="group" aria-label={label}>
      {options.map(([v, text]) => (
        <button key={v} type="button" aria-pressed={v === value} onClick={() => onChange(v)}>
          {text}
        </button>
      ))}
    </div>
  );
}

export const Message = ({ children, ...p }) => (
  <p className="hg-msg" role="alert" {...p}>
    <Icon kind="warning" />
    <span>{children}</span>
  </p>
);

export function Field({ label, hint, error, as: Tag = "input", maths = false, children, ...p }) {
  const id = useId();
  return (
    <div className="field">
      <label htmlFor={id} className="hg-lab">
        {label} {hint && <span className="hg-quiet hint">{hint}</span>}
      </label>
      <Tag id={id} className={`hg-field${maths ? " maths" : ""}`} aria-invalid={error ? true : undefined} aria-describedby={error ? `${id}-e` : undefined} {...p}>
        {children}
      </Tag>
      {error && <Message id={`${id}-e`}>{error}</Message>}
    </div>
  );
}

/** A button that opens the file picker and hands over the file's text. */
export function FileButton({ accept, onText, primary, disabled, children }) {
  const onChange = async (e) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (file) onText(await file.text(), file.name);
  };
  return (
    <label className={`hg-btn file${primary ? " primary" : ""}${disabled ? " off" : ""}`}>
      {children}
      <input type="file" accept={accept} onChange={onChange} disabled={disabled} />
    </label>
  );
}

export function OfflineNotice({ onRetry, children }) {
  return (
    <div className="hg-notice" role="alert">
      <Icon kind="offline" />
      <p>
        <strong>The checker can't be reached.</strong> {children}
      </p>
      {onRetry && (
        <button type="button" className="hg-btn" onClick={onRetry}>
          Try again
        </button>
      )}
    </div>
  );
}

/** One measure per row, so one colour. rows: [{ key, name, value, note?, tip? }] */
export function Bars({ rows, selected, onSelect, narrow = false }) {
  const max = Math.max(1, ...rows.map((r) => r.value));
  return (
    <div className={`hg-bars${narrow ? " narrow" : ""}`}>
      {rows.map((r) => {
        const inner = (
          <>
            <span className="t">{r.name}</span>
            <span className="g">
              <i style={{ width: `calc((100% - 62px) * ${r.value / max})` }} />
              <span className="v">{r.note ?? r.value}</span>
            </span>
          </>
        );
        return onSelect ? (
          <button key={r.key} type="button" className="hg-barrow" aria-pressed={r.key === selected} title={r.tip} onClick={() => onSelect(r.key)}>
            {inner}
          </button>
        ) : (
          <div key={r.key} className="hg-barrow" title={r.tip}>
            {inner}
          </div>
        );
      })}
    </div>
  );
}
