// One example for each kind of outcome. Questions and answers read like real tutor output.
export const EXAMPLES = [
  {
    name: "Correct with work",
    level: "Algebra I",
    question: "Solve for x: 3(x - 4) = 2x + 5",
    answer: "Expand the left side: 3x - 12 = 2x + 5\nSubtract 2x from both sides: x - 12 = 5\nAdd 12 to both sides: x = 17",
  },
  {
    name: "Wrong final answer",
    level: "Algebra I",
    question: "Solve for x: 2x + 6 = 14",
    answer: "Subtract 6 from both sides: 2x = 8\nDivide by 2: x = 5\nFinal answer: x = 5",
  },
  {
    name: "Missing a root",
    level: "Algebra II",
    question: "Solve x^2 - 5x + 6 = 0",
    answer: "Factor: (x - 2)(x - 3) = 0\nSo x = 2",
  },
  {
    name: "Right answer with a bad step",
    level: "Calculus",
    question: "Find f'(x) if f(x) = x sin(x) + x",
    answer: "Differentiate term by term\nd/dx[x sin(x)] = x cos(x) + sin(x)\nd/dx[x] = x\nSo f'(x) = x cos(x) + sin(x) + 1",
  },
  {
    name: "Out of scope",
    level: "Pre-Algebra",
    question: "A shirt costs $40 and is on sale for 25% off. What is the sale price?",
    answer: "25% of 40 is 10, so the sale price is 40 - 10 = $30.",
  },
];

// Shown on the Live check until an answer has been entered: the error in step 2 is confirmed by step 3,
// before the final answer is written.
export const LIVE_EXAMPLE = {
  name: "Stopped before the final answer",
  level: "Algebra I",
  question: "Solve for x: 3(x - 4) = 9",
  answer: "Expand the brackets: 3x - 12 = 9\nAdd 12 to both sides: 3x = 3\nDivide by 3: x = 1\nFinal answer: x = 1",
};
