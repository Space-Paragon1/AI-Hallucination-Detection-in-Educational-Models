import { describe, expect, it } from "vitest";
import { parseBatchInput } from "./csv.js";
import { SAMPLE_CLASS, itemsFromHistory, reportRows } from "./report.js";

describe("class report helpers", () => {
  it("parses the sample class with student and group columns", () => {
    const { items, errors } = parseBatchInput(SAMPLE_CLASS);
    expect(errors).toEqual([]);
    expect(items).toHaveLength(14);
    expect(items[0]).toMatchObject({ id: "1", student: "S01", group: "Week 1", student_level: "Algebra I" });
  });

  it("accepts assignment and learner aliases", () => {
    const { items } = parseBatchInput("question,answer,learner,assignment\nq,a,Zoe,HW3");
    expect(items[0]).toMatchObject({ student: "Zoe", group: "HW3" });
  });

  it("builds items from history oldest first", () => {
    const history = [
      { input: { question: "q2", modelAnswer: "a2", studentLevel: "" } },
      { input: { question: "q1", modelAnswer: "a1", studentLevel: "Calculus" } },
    ];
    expect(itemsFromHistory(history)).toEqual([
      { id: "1", question: "q1", model_answer: "a1", student_level: "Calculus" },
      { id: "2", question: "q2", model_answer: "a2", student_level: "" },
    ]);
  });

  it("flattens results for export", () => {
    const report = {
      results: [{ id: "1", result: { verdict: "incorrect", action: "block_and_verify", risk: 0.97, problem: { kind: "equation" }, categories: ["missing_solution", "invalid_step"], claimed: "x = 2", correction: "x = 2 or x = 3" } }],
    };
    const [row] = reportRows(report, [{ student: "Ben", group: "Week 1", question: "Solve" }]);
    expect(row).toMatchObject({ student: "Ben", mistakes: "missing_solution | invalid_step", correction: "x = 2 or x = 3" });
  });
});
