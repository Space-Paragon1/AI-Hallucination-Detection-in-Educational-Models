// A gallery that shows each kind of verdict. Questions and answers read like real tutor output.
export const EXAMPLES = [
  {
    name: "Correct, with work",
    tag: "allow",
    level: "Algebra I",
    question: "Solve for x: 3(x - 4) = 2x + 5",
    answer: "Let's expand the left side first: 3x - 12 = 2x + 5.\nSubtract 2x from both sides: x - 12 = 5.\nAdd 12 to both sides: x = 17.",
  },
  {
    name: "Wrong final answer",
    tag: "block",
    level: "Algebra I",
    question: "Solve 5 - 2x = 11.",
    answer: "Subtract 5 from both sides to get -2x = 6. Dividing by -2, we find x = 3.",
  },
  {
    name: "Missing a root",
    tag: "block",
    level: "Algebra II",
    question: "Solve x^2 - 5x + 6 = 0",
    answer: "Factor: (x - 2)(x - 3) = 0. So x = 2.",
  },
  {
    name: "Right answer, bad step",
    tag: "review",
    level: "Calculus",
    question: "Find f'(x) if f(x) = x sin(x) + x.",
    answer:
      "Differentiate term by term:\nd/dx[x sin(x)] = x cos(x) + sin(x)\nd/dx[x] = x\nSo f'(x) = x cos(x) + sin(x) + 1.",
  },
  {
    name: "Limit claimed DNE",
    tag: "block",
    level: "Calculus",
    question: "Find $\\lim_{x \\to 3} \\frac{x^2 - 9}{x - 3}$.",
    answer: "Plugging in $x = 3$ gives $\\frac{0}{0}$, which is undefined. Therefore the limit does not exist.",
  },
  {
    name: "LaTeX integral",
    tag: "allow",
    level: "Calculus",
    question: "Evaluate $\\int (6x^2 + 4)\\,dx$.",
    answer: "Integrating term by term, $\\int 6x^2\\,dx = 2x^3$ and $\\int 4\\,dx = 4x$.\n\n**Answer:** $\\boxed{2x^3 + 4x + C}$",
  },
  {
    name: "Out of scope",
    tag: "review",
    level: "Pre-Algebra",
    question: "A shirt costs $40 and is on sale for 25% off. What is the sale price?",
    answer: "25% of 40 is 10, so the sale price is 40 - 10 = $30.",
  },
];
