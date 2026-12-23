// What the result page says about one checked answer: the headline, a row per step, and which rows to fold.
import { verifiedAnswer } from "./format.js";
import { splitStep, widthOf } from "./maths.js";

/** The three outcomes, by API action. */
export const OUTCOME = { allow: "allow", ask_clarifying_or_verify: "review", block_and_verify: "block" };
export const outcomeOf = (result) => OUTCOME[result.action] || "review";

const hasStep = (c) => c.step !== null && c.step !== undefined;
const finalCheck = (result) => result.checks.find((c) => c.name === "final_answer" && !hasStep(c));

/** "Invalid step: 2x = 8 does not imply x = 5 (solution changes ...)." in the parts the margin shows. */
export function splitMessage(message) {
  const m = /^([A-Z][a-z]+(?: [a-z]+){1,2}): ([\s\S]+)$/.exec(message);
  const reason = m ? m[1][0].toLowerCase() + m[1].slice(1) : "";
  const body = m ? m[2] : message;
  const tail = /^([\s\S]*?)\s*\((solutions? [\s\S]*)\)\.?$/.exec(body);
  if (!tail) return { reason, text: body };
  return { reason, text: `${tail[1]}.`, detail: `${tail[2][0].toUpperCase()}${tail[2].slice(1)}.` };
}

const list = (numbers) => (numbers.length < 2 ? String(numbers[0]) : `${numbers.slice(0, -1).join(", ")} and ${numbers.at(-1)}`);

/** Outcome, what to do, and why, in one line. */
export function headline(result, titles) {
  const title = titles[result.verdict];
  const failed = result.steps.filter((s) => s.status === "fail").map((s) => s.index + 1);
  const outcome = outcomeOf(result);
  if (outcome === "allow") return { title, guidance: "Safe to show to the student.", detail: "" };
  if (outcome === "review") {
    const m = /^([^:]+:)\s*(.+)$/.exec(result.guidance);
    return m ? { title, guidance: m[1], detail: m[2] } : { title, guidance: result.guidance, detail: "" };
  }
  const guidance = "Do not show this to the student.";
  if (result.verdict === "flawed_reasoning") {
    const which = failed.length > 1 ? `steps ${list(failed)} are not valid` : `step ${failed[0]} is not valid`;
    return { title, guidance, detail: failed.length ? `The final answer is right, but ${which}.` : "The final answer is right, but the reasoning is not." };
  }
  if (failed.length) return { title, guidance, detail: `The working goes wrong at step ${failed[0]}${result.steps.length > 12 ? ` of ${result.steps.length}` : ""}.` };
  return { title, guidance, detail: finalCheck(result)?.message || result.reasons[0] || "" };
}

/** Why there is no verified answer to show. */
export function noAnswerReason(result) {
  if (verifiedAnswer(result)) return "";
  const why = result.verdict === "unverified" ? finalCheck(result)?.message || result.reasons[0] : "";
  return why ? `None. ${why}` : "None";
}

const squash = (s) => String(s || "").replace(/[\s*$.]/g, "");

/** One row per step: { n, label, parts, status, word, reason, text, detail, notes }.
 *
 * After a failed step, a step the API passes only follows from what came before it, mistake included, so it is
 * shown as "No new error" and never as "Verified". */
export function stepRows(result) {
  const { steps, checks } = result;
  const firstFail = steps.findIndex((s) => s.status === "fail");
  const finalRight = finalCheck(result)?.status === "pass";
  return steps.map((s, i) => {
    const messages = checks.filter((c) => c.step === s.index && c.status !== "pass").map((c) => c.message);
    const row = { n: s.index + 1, label: steps.length === 1 ? "Answer" : `Step ${s.index + 1}`, parts: splitStep(s.text), notes: [] };
    if (s.status === "fail") {
      const [first, ...rest] = messages;
      const { reason, text, detail } = splitMessage(first || "This step fails the exact check.");
      return { ...row, status: "failed", word: reason ? `Failed: ${reason}` : "Failed", why: text, detail, notes: rest };
    }
    const base = { ...row, notes: messages };
    if (s.status === "pass") {
      return firstFail >= 0 && i > firstFail ? { ...base, status: "none", word: "No new error" } : { ...base, status: "verified", word: "Verified" };
    }
    if (finalRight && i === steps.length - 1 && result.claimed && squash(s.text).includes(squash(result.claimed))) {
      return { ...base, status: "verified", word: "Final answer verified" };
    }
    return { ...base, status: "none", word: "Not checked" };
  });
}

export const FOLD_ABOVE = 12;

/** Fold a long answer around what matters: each failed step with the step before it, and the last step.
 * Returns rows and { group: [rows], from, to } entries. */
export function foldRows(rows) {
  if (rows.length <= FOLD_ABOVE) return rows;
  const failed = rows.map((r, i) => (r.status === "failed" ? i : -1)).filter((i) => i >= 0);
  const keep = new Set([rows.length - 1, ...failed, ...failed.map((i) => i - 1)]);
  if (!failed.length) [0, 1].forEach((i) => keep.add(i));
  const out = [];
  let run = [];
  const flush = () => {
    if (run.length > 1) out.push({ group: run, from: run[0].n, to: run.at(-1).n, ...groupState(run) });
    else out.push(...run);
    run = [];
  };
  rows.forEach((r, i) => {
    if (keep.has(i)) {
      flush();
      out.push(r);
    } else run.push(r);
  });
  flush();
  return out;
}

function groupState(run) {
  const words = [...new Set(run.map((r) => r.word))];
  if (words.length === 1) return { status: run[0].status, word: words[0] === "Verified" ? `All ${run.length} verified` : words[0] };
  const tally = words.map((w) => `${run.filter((r) => r.word === w).length} ${w.toLowerCase()}`);
  return { status: "none", word: tally.join(", ") };
}

/** Type size for a sheet of working, from its longest line: "" (largest), "md" or "sm". */
export function sizeFor(rows) {
  const widest = Math.max(0, ...rows.map((r) => (r.parts.maths ? widthOf(r.parts.maths) : 0)));
  return widest <= 18 ? "" : widest <= 34 ? "md" : "sm";
}

export function claimSize(...values) {
  const widest = Math.max(0, ...values.filter(Boolean).map(widthOf));
  return widest <= 5 ? "" : widest <= 8 ? "md" : "sm";
}

/** The steps to show while an answer is being checked, before the API has split it. */
export function draftSteps(answer) {
  return answer.split(/\n+/).map((s) => s.trim()).filter(Boolean);
}
