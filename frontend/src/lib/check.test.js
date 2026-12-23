import { describe, expect, it } from "vitest";
import { claimSize, foldRows, headline, noAnswerReason, splitMessage, stepRows } from "./check.js";
import { VERDICTS } from "./format.js";

const step = (index, text, status) => ({ index, text, status });
const WRONG = {
  action: "block_and_verify",
  verdict: "incorrect",
  claimed: "x = 5",
  correction: "x = 4",
  reasons: ["x = 5 does not satisfy the equation."],
  guidance: "Do not show this answer.",
  steps: [step(0, "Subtract 6 from both sides: 2x = 8", "pass"), step(1, "Divide by 2: x = 5", "fail"), step(2, "Final answer: x = 5", "pass")],
  checks: [
    { name: "final_answer", status: "fail", step: null, message: "x = 5 does not satisfy the equation." },
    { name: "step", status: "fail", step: 1, message: "Invalid step: 2x = 8 does not imply x = 5 (solution changes from x = 4 to x = 5)." },
  ],
};

describe("result page", () => {
  it("splits a message into a reason, the explanation and the detail", () => {
    expect(splitMessage(WRONG.checks[1].message)).toEqual({
      reason: "invalid step",
      text: "2x = 8 does not imply x = 5.",
      detail: "Solution changes from x = 4 to x = 5.",
    });
    expect(splitMessage("The answer says the limit does not exist.")).toEqual({ reason: "", text: "The answer says the limit does not exist." });
  });

  it("never marks a step after the mistake as verified", () => {
    const rows = stepRows(WRONG);
    expect(rows.map((r) => [r.status, r.word])).toEqual([["verified", "Verified"], ["failed", "Failed: invalid step"], ["none", "No new error"]]);
    expect(rows[1].why).toBe("2x = 8 does not imply x = 5.");
  });

  it("marks the line that states a verified final answer", () => {
    const right = {
      ...WRONG,
      claimed: "(x - 2)(x - 3)",
      steps: [step(0, "(x - 2)(x - 3)", "unchecked")],
      checks: [{ name: "final_answer", status: "pass", step: null, message: "Verified." }],
    };
    expect(stepRows(right)[0]).toMatchObject({ label: "Answer", status: "verified", word: "Final answer verified" });
    expect(stepRows({ ...right, checks: [] })[0].word).toBe("Not checked");
  });

  it("writes the headline for each outcome", () => {
    expect(headline(WRONG, VERDICTS)).toEqual({
      title: "Wrong answer",
      guidance: "Do not show this to the student.",
      detail: "The working goes wrong at step 2.",
    });
    expect(headline({ ...WRONG, verdict: "flawed_reasoning" }, VERDICTS).detail).toBe("The final answer is right, but step 2 is not valid.");
    expect(headline({ ...WRONG, steps: [] }, VERDICTS).detail).toBe("x = 5 does not satisfy the equation.");
    const review = { ...WRONG, action: "ask_clarifying_or_verify", verdict: "unverified", correction: null, steps: [], guidance: "Show with caution: ask the student to check it." };
    expect(headline(review, VERDICTS)).toMatchObject({ guidance: "Show with caution:", detail: "ask the student to check it." });
    expect(noAnswerReason(review)).toBe("None. x = 5 does not satisfy the equation.");
    expect(noAnswerReason(WRONG)).toBe("");
  });

  it("folds a long answer around the failed step and loses no step", () => {
    const steps = Array.from({ length: 22 }, (_, i) => step(i, `x = ${i}`, i === 16 ? "fail" : i < 16 ? "pass" : "unchecked"));
    const rows = foldRows(stepRows({ ...WRONG, claimed: "none", steps, checks: [] }));
    expect(rows.map((r) => (r.group ? `${r.from}-${r.to}: ${r.word}` : r.n))).toEqual(["1-15: All 15 verified", 16, 17, "18-21: Not checked", 22]);
    expect(rows.reduce((n, r) => n + (r.group?.length || 1), 0)).toBe(22);
    const fine = foldRows(stepRows({ ...WRONG, claimed: "none", steps: steps.map((s) => ({ ...s, status: s.index % 2 ? "pass" : "unchecked" })), checks: [] }));
    expect(fine[2]).toMatchObject({ from: 3, to: 21, word: "10 not checked, 9 verified" });
  });

  it("sizes claims to fit the margin", () => {
    expect(claimSize("x = 5", "x = 4")).toBe("");
    expect(claimSize("x = 3 or x = -3")).toBe("sm");
    expect(claimSize(null, "")).toBe("");
  });
});
