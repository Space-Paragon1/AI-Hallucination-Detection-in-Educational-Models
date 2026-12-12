// Pure helpers for the class report (teacher dashboard).

export const SAMPLE_CLASS = `id,student,group,student_level,question,model_answer
1,Ana,Week 1,Algebra I,"Solve 2x + 3 = 11","2x = 8, so x = 4."
2,Ana,Week 1,Algebra I,"Solve -3x + 4 >= 10","-3x >= 6, so x >= -2."
3,Ben,Week 1,Algebra I,"Solve x^2 - 5x + 6 = 0","(x - 2)(x - 3) = 0, so x = 2."
4,Ben,Week 1,Algebra I,"Solve 2x + 7 < 3","2x < -4, so x <= -2."
5,Cy,Week 1,Algebra I,"Evaluate 18 / 3 + 4","18 / 3 = 5, so the answer is 9."
6,Cy,Week 2,Precalculus,"Solve 2sin(x) - 1 = 0 for 0 <= x < 2pi","sin x = 1/2, so x = pi/6."
7,Ana,Week 2,Precalculus,"Find the general solution of 2cos(x) + 1 = 0","cos x = -1/2, so x = 2pi/3 + 2kpi or x = 4pi/3 + 2kpi, k an integer."
8,Ben,Week 2,Precalculus,"Solve 2cos(x) + 1 = 0 for 0° <= x < 360°","cos x = -1/2, so x = 120° or x = 240°."
9,Dee,Week 2,Calculus,"Find the derivative of x^2 sin(x)","d/dx[x^2 sin x] = 2x cos x. So the derivative is 2x sin(x) + x^2 cos(x)."
10,Dee,Week 2,Calculus,"Find the integral of 6x^2","The integral is 2x^3."
11,Cy,Week 2,Algebra I,"What is the smallest integer x such that 3x > 7?","x > 7/3, so the smallest integer is 2."
12,Dee,Week 2,Algebra I,"A train travels 180 miles at 60 mph. How long does it take?","It takes 3 hours."
13,Ben,Week 2,Precalculus,"Find the determinant of A = [[2, 3], [1, 4]]","det(A) = 2*4 + 3*1 = 11."
14,Ana,Week 2,Algebra II,"Prove that (x + 2)^2 - x^2 = 4x + 4","LHS = (x + 2)^2 - x^2 = x^2 + 4 - x^2 = 4, which is not 4x + 4, so it is not an identity."`;

/** Items for a report from the "Check one answer" history (newest first in history; oldest first here). */
export function itemsFromHistory(history) {
  return [...history].reverse().map((h, i) => ({
    id: String(i + 1),
    question: h.input.question,
    model_answer: h.input.modelAnswer,
    student_level: h.input.studentLevel || "",
  }));
}

/** One flat row per answer, for CSV export. */
export function reportRows(report, items) {
  return report.results.map((r, i) => ({
    id: r.id ?? "",
    student: items[i]?.student || "",
    group: items[i]?.group || "",
    question: items[i]?.question || "",
    verdict: r.result.verdict,
    action: r.result.action,
    risk: r.result.risk,
    topic: r.result.problem.kind,
    mistakes: (r.result.categories || []).join(" | "),
    claimed: r.result.claimed || "",
    correction: r.result.correction || "",
  }));
}

/** Bar widths as a share of the largest value (0 for an all-zero list). */
export function barShares(values) {
  const max = Math.max(0, ...values);
  return values.map((v) => (max > 0 ? v / max : 0));
}

/** "3 of 4" style rate text; "–" when nothing was decided. */
export function rateText(rate) {
  return rate === null || rate === undefined ? "–" : `${Math.round(rate * 100)}%`;
}
