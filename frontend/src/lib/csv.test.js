import { describe, expect, it } from "vitest";
import { parseBatchInput, parseCSV, toCSV } from "./csv.js";

describe("csv", () => {
  it("round-trips quotes, commas and newlines", () => {
    const rows = [{ a: 'say "hi", ok', b: "line1\nline2" }];
    const text = toCSV(rows, ["a", "b"]);
    expect(parseCSV(text)).toEqual([["a", "b"], ['say "hi", ok', "line1\nline2"]]);
  });

  it("parses CSV batches with header aliases", () => {
    const { items, errors } = parseBatchInput("prompt,answer,level\nSolve 2x = 4,x = 2,Algebra I\n,missing,\n");
    expect(errors).toEqual(["Row 2 has no question. Add one or remove the row."]);
    expect(items).toEqual([{ id: "1", question: "Solve 2x = 4", model_answer: "x = 2", student_level: "Algebra I" }]);
  });

  it("parses JSON Lines and JSON arrays", () => {
    const jsonl = '{"question": "q1", "model_answer": "a1"}\n{"question": "q2", "answer": "a2", "id": "x"}';
    expect(parseBatchInput(jsonl).items.map((i) => i.id)).toEqual(["1", "x"]);
    expect(parseBatchInput('[{"question": "q", "model_answer": "a"}]').items).toHaveLength(1);
    expect(parseBatchInput("{bad").errors).toEqual(["Line 1 is not valid JSON."]);
  });

  it("rejects CSV without required columns", () => {
    expect(parseBatchInput("foo,bar\n1,2").errors[0]).toMatch(/header row/);
  });
});
