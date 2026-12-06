import { describe, expect, it } from "vitest";
import { featureName, featureValue, pct } from "./format.js";

describe("format", () => {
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
});
