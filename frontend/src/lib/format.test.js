import { describe, expect, it } from "vitest";
import { answerRows, featureName, featureValue, modelNote, pct, reviewOrder, verifiedAnswer } from "./format.js";

describe("format", () => {
  it("orders rows for review: highest risk first, stable among ties", () => {
    const rows = [{ id: "a", risk: 0.5 }, { id: "b", risk: 0.95 }, { id: "c", risk: 0.58 }, { id: "d", risk: 0.5 }, { id: "e", risk: 0.02 }];
    expect(reviewOrder(rows).map((r) => r.id)).toEqual(["b", "c", "a", "d", "e"]);
    expect(rows.map((r) => r.id)).toEqual(["a", "b", "c", "d", "e"]);
  });
  it("explains the model probability by source", () => {
    expect(modelNote({ source: "model+evidence", evidence_bounds: [0.9, 1] })).toBe("clipped to 90%–100% by the verdict");
    expect(modelNote({ source: "review-model+evidence", evidence_bounds: [0.5, 0.59] })).toContain("review band 50%–59%");
  });
  it("formats percentages", () => {
    expect(pct(0.123)).toBe("12%");
    expect(pct(0.123, 1)).toBe("12.3%");
    expect(pct(null)).toBe("–");
  });
  it("describes feature values in plain language", () => {
    expect(featureValue("final_pass", 0)).toBe("no");
    expect(featureValue("answer_found", 1)).toBe("yes");
    expect(featureValue("n_steps_log", Math.log1p(4))).toBe("4");
    expect(featureValue("novel_number_frac", 0.5)).toBe("50%");
    expect(featureValue("step_fail", 2)).toBe("2");
    expect(featureName("final_fail")).toBe("Final answer contradicted");
    expect(featureName("something_new")).toBe("something new");
  });
  it("shows the tutor's form of an answer that was proven right", () => {
    const right = { verdict: "correct", claimed: "x^2 cos(x) + 2x sin(x)", correction: "x(x cos(x) + 2 sin(x))" };
    expect(answerRows(right)).toEqual([{ label: "Final answer (verified)", value: right.claimed, className: "verified" }]);
    expect(verifiedAnswer(right)).toBe(right.claimed);
    expect(verifiedAnswer({ ...right, verdict: "flawed_reasoning" })).toBe(right.claimed);
  });
  it("shows the claim struck through next to the verified answer when it is wrong", () => {
    const wrong = { verdict: "incorrect", claimed: "x = 5", correction: "x = 4" };
    expect(answerRows(wrong).map((r) => [r.label, r.value, r.className])).toEqual([
      ["Answer claims", "x = 5", "claimed-wrong"],
      ["Verified answer", "x = 4", "verified"],
    ]);
    expect(verifiedAnswer(wrong)).toBe("x = 4");
    expect(answerRows({ verdict: "unverified", claimed: "30" })).toEqual([
      { label: "Answer claims", value: "30", className: undefined },
    ]);
    expect(verifiedAnswer({ verdict: "unverified", claimed: "30" })).toBe("");
  });
});
