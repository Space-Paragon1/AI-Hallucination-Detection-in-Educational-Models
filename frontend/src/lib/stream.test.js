import { describe, expect, it } from "vitest";
import { advance, alertState, lastBoundary, nextBoundary, paceFor, typingParts } from "./stream.js";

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

  it("advances at the chosen speed without passing the end", () => {
    expect(advance(0, 100, 2)).toBeCloseTo(4 * advance(0, 100, 0.5));
    expect(advance(99.9, 100, 2)).toBe(100);
    expect(paceFor(4000)).toBe(10); // a long answer still plays in about 16 seconds
  });

  it("finds the end of the next step", () => {
    expect(nextBoundary("2x = 12\nx = 6", 0)).toBe(8);
    expect(nextBoundary("2x = 12\nx = 6", 8)).toBe(13);
  });

  it("lays out a step while it is being written", () => {
    expect(typingParts("D")).toEqual({ note: "D" });
    expect(typingParts("x")).toEqual({ maths: "x" });
    expect(typingParts("Divide by")).toEqual({ note: "Divide by" });
    expect(typingParts("Divide by 2:")).toEqual({ note: "Divide by 2" });
    expect(typingParts("Divide by 2: x = 5")).toEqual({ note: "Divide by 2", maths: "x = 5" });
    expect(typingParts("Square it: x^")).toEqual({ note: "Square it", maths: "x" });
  });

  it("separates confirmed and provisional alerts", () => {
    const progress = {
      checked_chars: 57,
      steps: [{ status: "pass" }, { status: "fail" }],
      alerts: [{ step: 1, confirmed: false }],
    };
    expect(alertState(progress)).toEqual({ confirmed: null, provisional: { step: 1, confirmed: false } });
  });
});
