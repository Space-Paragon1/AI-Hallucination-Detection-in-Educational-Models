export const ACTIONS = {
  allow: { label: "Allow", tone: "good", icon: "✓", short: "Safe to show" },
  ask_clarifying_or_verify: { label: "Review", tone: "warning", icon: "!", short: "Show with caution" },
  block_and_verify: { label: "Block", tone: "critical", icon: "✕", short: "Do not show" },
};

export const VERDICTS = {
  correct: "Verified correct",
  incorrect: "Wrong answer",
  flawed_reasoning: "Right answer, invalid reasoning",
  unverified: "Could not be verified",
};

export const STEP_STATUS = {
  pass: { icon: "✓", label: "verified" },
  fail: { icon: "✕", label: "fails verification" },
  unchecked: { icon: "·", label: "not checked" },
};

export function pct(x, digits = 0) {
  if (x === null || x === undefined || Number.isNaN(x)) return "–";
  return `${(x * 100).toFixed(digits)}%`;
}

const FEATURE_NAMES = {
  final_pass: "Final answer verified",
  final_fail: "Final answer contradicted",
  final_inconclusive: "Final answer not checkable",
  step_fail: "Failing steps",
  arithmetic_fail: "Arithmetic errors",
  step_warn: "Step warnings",
  verified_step_frac: "Share of steps verified",
  relations_checked: "Relations checked",
  problem_supported: "Problem type supported",
  answer_found: "Final answer found",
  missing_constant: "Missing + C",
  approximate_claim: "Approximate claim",
  hedge_count: "Hedging language",
  confident_count: "Overconfident language",
  self_correction: "Self-corrections",
  mentions_check: "Mentions a check",
  has_final_marker: "States a final answer",
  n_steps_log: "Number of steps",
  answer_len_log: "Answer length",
  relation_count_log: "Number of equations",
  novel_number_frac: "Numbers not in the question",
};

export const featureName = (key) => FEATURE_NAMES[key] || key.replaceAll("_", " ");

const BINARY = new Set([
  "final_pass",
  "final_fail",
  "final_inconclusive",
  "step_warn",
  "problem_supported",
  "answer_found",
  "missing_constant",
  "approximate_claim",
  "self_correction",
  "mentions_check",
  "has_final_marker",
]);

/** Human-readable value of a feature as the model saw it. */
export function featureValue(key, value) {
  if (value === undefined || value === null) return "";
  if (BINARY.has(key)) return value >= 0.5 ? "yes" : "no";
  if (key.endsWith("_log")) return String(Math.round(Math.expm1(value)));
  if (key.endsWith("_frac")) return pct(value);
  return String(Math.round(value * 100) / 100);
}
