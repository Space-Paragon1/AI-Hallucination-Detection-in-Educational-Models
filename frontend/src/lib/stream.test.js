import { describe, expect, it } from "vitest";
import { advance, alertState, lastBoundary, progressText } from "./stream.js";

describe("live check helpers", () => {
  it("finds the last step boundary", () => {
    expect(lastBoundary("")).toBe(0);
    expect(lastBoundary("2x = 12")).toBe(0);
    expect(lastBoundary("2x = 12\nx")).toBe(8);
    expect(lastBoundary("So x = 1.")).toBe(0); // may still become 1.5
    expect(lastBoundary("So x = 1.5. Then")).toBe(12);
    expect(lastBoundary("2x = 12 -> x = 6")).toBe(11);
    expect(lastBoundary("a = 1; b")).toBe(6);
  });

  it("advances without passing the end", () => {
    expect(advance(0, 10, "slow")).toBe(1);
    expect(advance(0, 10)).toBe(3);
    expect(advance(8, 10, "fast")).toBe(10);
  });

  it("separates confirmed and provisional alerts", () => {
    const progress = {
      checked_chars: 57,
      steps: [{ status: "pass" }, { status: "fail" }],
      alerts: [{ step: 1, confirmed: false }],
    };
    expect(alertState(progress)).toEqual({ confirmed: null, provisional: { step: 1, confirmed: false } });
    expect(progressText(progress, 66)).toBe("Checked 57 of 66 characters · 1 step verified · a possible error");
    expect(progressText(null, 0)).toBe("");
    expect(progressText(null, 5)).toBe("Waiting for the first complete step…");
  });
});
