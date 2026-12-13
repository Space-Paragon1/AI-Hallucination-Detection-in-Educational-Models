import { describe, expect, it } from "vitest";
import { isDone, nextUndone, parseBatch, progress, toJSONL, validAnnotator } from "./labels.js";

const BATCH = [
  JSON.stringify({ batch: "t1_01", id: "a", question: "Solve 2x = 4", steps: ["2x = 4", "x = 2"] }),
  "not json",
  JSON.stringify({ batch: "t1_01", id: "b", question: "Solve x + 1 = 3", steps: [] }),
  JSON.stringify({ batch: "t1_01", id: "c", question: "Solve x + 1 = 3", steps: ["x = 3"], student_level: "Algebra I" }),
  JSON.stringify({ batch: "t1_01", id: "a", question: "dup", steps: ["dup"] }),
].join("\n");

describe("labels", () => {
  it("parses a batch, reporting bad lines and dropping duplicates", () => {
    const { items, errors, batch } = parseBatch(BATCH);
    expect(batch).toBe("t1_01");
    expect(items.map((i) => i.id)).toEqual(["a", "c"]);
    expect(items[1].studentLevel).toBe("Algebra I");
    expect(errors).toEqual(["line 2: not JSON", "line 3: needs id, question and steps"]);
  });

  it("requires a first wrong step for the error labels", () => {
    expect(isDone({ label: "correct" })).toBe(true);
    expect(isDone({ label: "unsure" })).toBe(true);
    expect(isDone({ label: "wrong_answer" })).toBe(false);
    expect(isDone({ label: "flawed_reasoning", step: 0 })).toBe(true);
    expect(isDone(undefined)).toBe(false);
  });

  it("tracks progress and finds the next unlabelled answer", () => {
    const { items } = parseBatch(BATCH);
    const labels = { a: { label: "correct" } };
    expect(progress(items, labels)).toEqual({ done: 1, total: 2 });
    expect(nextUndone(items, labels, 0)).toBe(1);
    expect(nextUndone(items, { ...labels, c: { label: "unsure" } }, 0)).toBe(-1);
  });

  it("exports finished labels only, in the build format", () => {
    const { items } = parseBatch(BATCH);
    const labels = { a: { label: "wrong_answer", step: 1, note: "  sign  ", ts: "2026-01-01T00:00:00Z" }, c: { label: "wrong_answer" } };
    const lines = toJSONL(items, labels, "t1").split("\n").map((l) => JSON.parse(l));
    expect(lines).toEqual([
      { id: "a", batch: "t1_01", annotator: "t1", label: "wrong_answer", first_error_step: 1, note: "sign", ts: "2026-01-01T00:00:00Z" },
    ]);
  });

  it("accepts short codes, not names with spaces", () => {
    expect(validAnnotator("t1")).toBe(true);
    expect(validAnnotator("Jane Doe")).toBe(false);
    expect(validAnnotator("")).toBe(false);
  });
});
