import { ACTIONS, pct } from "../lib/format.js";

/** A meter: risk on a 0-100% track, with this student level's review and block thresholds marked. */
export default function RiskMeter({ risk, thresholds, action }) {
  const tone = ACTIONS[action]?.tone || "neutral";
  const marks = [
    { at: thresholds.medium, label: "review" },
    { at: thresholds.high, label: "block" },
  ];
  return (
    <div className="meter">
      <div className="meter-head">
        <span className="meter-title">Hallucination risk</span>
        <span className="meter-value">{pct(risk)}</span>
      </div>
      <div
        className="meter-track"
        role="meter"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(risk * 100)}
        aria-valuetext={`${pct(risk)}; review at ${pct(thresholds.medium)}, block at ${pct(thresholds.high)}`}
      >
        <div className={`meter-fill tone-${tone}`} style={{ width: `${Math.max(risk * 100, 1.5)}%` }} />
        {marks.map((m) => (
          <div key={m.label} className="meter-mark" style={{ left: `${m.at * 100}%` }} aria-hidden="true" />
        ))}
      </div>
      <div className="meter-scale" aria-hidden="true">
        {marks.map((m) => (
          <span key={m.label} style={{ left: `${m.at * 100}%` }}>
            {m.label} {pct(m.at)}
          </span>
        ))}
      </div>
    </div>
  );
}
