import { describe, expect, it } from "vitest";
import { EXAMPLES, LIVE_EXAMPLE } from "./examples.js";
import { parseMaths, segment, spoken, splitStep } from "./maths.js";
import { SAMPLE_CLASS } from "./report.js";

const maths = (text) => segment(text).filter((s) => s.type === "maths").map((s) => s.src);
// A compact form of the tree, for reading in tests.
const show = (nodes) =>
  nodes === null
    ? null
    : nodes
        .map((n) => {
          if (n.t === "frac") return `{${show(n.n)}|${show(n.d)}}`;
          if (n.t === "root") return `√{${show(n.c)}}`;
          if (n.t === "sup") return `^{${show(n.c)}}`;
          if (n.t === "sub") return `_{${show(n.c)}}`;
          if (n.t === "group") return `${n.open}${show(n.c)}${n.close}`;
          if (n.t === "seq") return show(n.c);
          if (n.t === "matrix") return `[${n.rows.map((r) => r.map(show).join(" ")).join(";")}]`;
          if (n.t === "comma") return ",";
          if (n.t === "slash") return "/";
          return n.v;
        })
        .join("");
const tex = (s) => show(parseMaths(s));

describe("finding maths in text", () => {
  it("separates maths from the words around it", () => {
    expect(maths("Solve for x: 2x + 6 = 14")).toEqual(["x", "2x + 6 = 14"]);
    expect(maths("2x = 8 does not imply x = 5 (solution changes from x = 4 to x = 5).")).toEqual(["2x = 8", "x = 5", "x = 4", "x = 5"]);
    expect(maths("Find f'(x) if f(x) = x sin(x) + x.")).toEqual(["f'(x)", "f(x) = x sin(x) + x"]);
    expect(maths("Factor: (x - 2)(x - 3) = 0. So x = 2.")).toEqual(["(x - 2)(x - 3) = 0", "x = 2"]);
  });
  it("leaves words, prices, plain numbers and the article a alone", () => {
    expect(maths("A shirt costs $40 and is on sale for 25% off. What is the sale price?")).toEqual([]);
    expect(maths("It costs $40 and then $50 more")).toEqual([]);
    expect(maths("Subtract 6 from both sides of a well-known x-axis problem")).toEqual([]);
    expect(maths("A geometry proof about the angles in a circle")).toEqual([]);
    expect(maths("What is a 2x + 1 worth?")).toEqual(["2x + 1"]);
  });
  it("keeps alternatives together and never drops a character", () => {
    expect(maths("x = 3 or x = -3")).toEqual(["x = 3 or x = -3"]);
    for (const text of ["Solve for x: 2x + 6 = 14", "x ≤ -2, i.e. (-∞, -2]", "So AB = [[0, 2], [15, 8]].", "It is an identity."]) {
      expect(segment(text).map((s) => s.src).join("")).toBe(text);
    }
  });
  it("reads LaTeX between dollar signs", () => {
    expect(maths("Find $\\lim_{x \\to 3} \\frac{x^2 - 9}{x - 3}$.")).toEqual(["\\lim_{x \\to 3} \\frac{x^2 - 9}{x - 3}"]);
    expect(maths("**Answer:** $\\boxed{2x^3 + C}$")).toEqual(["\\boxed{2x^3 + C}"]);
  });
});

describe("splitting a step", () => {
  it("puts the words above the maths they lead to", () => {
    expect(splitStep("Subtract 6 from both sides: 2x = 8")).toEqual({ note: "Subtract 6 from both sides", maths: "2x = 8" });
    expect(splitStep("So f'(x) = x cos(x) + sin(x) + 1.")).toEqual({ note: "So", maths: "f'(x) = x cos(x) + sin(x) + 1" });
    expect(splitStep("d/dx[x] = x")).toEqual({ maths: "d/dx[x] = x" });
    expect(splitStep("Subtract 2x from both sides: x - 12 = 5.")).toEqual({ note: "Subtract 2x from both sides", maths: "x - 12 = 5" });
  });
  it("keeps a line whole when words and maths are mixed", () => {
    expect(splitStep("Differentiate term by term")).toEqual({ note: "Differentiate term by term" });
    expect(splitStep("Divide both sides by 2x")).toEqual({ text: "Divide both sides by 2x" });
    expect(splitStep("Since 0 is not 12x, the statement is not an identity.")).toHaveProperty("text");
  });
});

describe("typesetting", () => {
  it("builds fractions, powers and roots", () => {
    expect(tex("(x + 1)/2")).toBe("{x+1|2}");
    expect(tex("5pi/6")).toBe("{5π|6}");
    expect(tex("sin(x)/x")).toBe("{sin(x)|x}");
    expect(tex("sqrt(3)/2")).toBe("{√{3}|2}");
    expect(tex("x^12 + x^(1/2) + 2^-1")).toBe("x^{12}+x^{1/2}+2^{−1}");
    expect(tex("d/dx[x sin(x)]")).toBe("{d|dx}[xsin(x)]");
    expect(tex("log_2(8) = 3")).toBe("log_{2}(8)=3");
  });
  it("keeps the slash where a fraction could be read two ways", () => {
    expect(tex("1/2x")).toBe("1/2x");
    expect(tex("1/2 x")).toBe("1/2x");
    expect(tex("sin x/2")).toBe("sinx/2");
    expect(tex("1/(2x)")).toBe("{1|2x}");
    expect(tex("(1/2)x")).toBe("({1|2})x");
  });
  it("shows signs, intervals and matrices", () => {
    expect(tex("x <= -2")).toBe("x≤−2");
    expect(tex("3*5 != 14")).toBe("3·5≠14");
    expect(tex("(-∞, -2]")).toBe("(−∞,−2]");
    expect(tex("[[1, 2], [3, -4]]")).toBe("[1 2;3 −4]");
    expect(tex("\\begin{pmatrix} 1 & 2 \\\\ 3 & 4 \\end{pmatrix}")).toBe("[1 2;3 4]");
  });
  it("reads common LaTeX and gives up on the rest", () => {
    expect(tex("\\lim_{x \\to 3} \\frac{x^2 - 9}{x - 3}")).toBe("lim_{x→3}{x^{2}−9|x−3}");
    expect(tex("\\int 6x^2\\,dx = 2x^3")).toBe("∫6x^{2}dx=2x^{3}");
    expect(tex("\\left(\\frac{1}{2}\\right)^2")).toBe("({1|2})^{2}");
    expect(tex("\\sqrt[3]{8} \\times 2")).toBe("√{8}×2");
    expect(parseMaths("\\overbrace{x}")).toBeNull();
    expect(parseMaths("x^")).toBeNull();
  });
  it("keeps every letter and digit of the examples, in order", () => {
    const letters = (s) => s.replaceAll("π", "pi").replace(/[^A-Za-z0-9]/g, "");
    const texts = [...EXAMPLES, LIVE_EXAMPLE].flatMap((e) => [e.question, e.answer]).concat(SAMPLE_CLASS);
    for (const src of texts.flatMap(maths)) {
      if (src.includes("\\")) continue;
      expect(letters(show(parseMaths(src)))).toBe(letters(src.replaceAll("sqrt", "")));
    }
  });
  it("speaks maths in words", () => {
    expect(spoken("x^2 - 5x + 6 = 0")).toBe("x squared minus 5x + 6 = 0");
    expect(spoken("\\frac{1}{2}")).toBe("(1) over (2)");
    expect(spoken("x = -3")).toBe("x = negative 3");
  });

  it("reads LaTeX that the API has flattened to text", () => {
    const [node, ...more] = parseMaths("((2xsqrt(x) - 1)/(x))");
    expect(more).toEqual([]);
    expect(node.t).toBe("frac");
    expect(node.n.slice(0, 3).map((n) => n.t)).toEqual(["num", "var", "root"]);
    expect(parseMaths("xcos(x)")[1]).toEqual({ t: "fn", v: "cos" });
    expect(parseMaths("asin(x)")[0]).toEqual({ t: "word", v: "asin" });
    // Brackets that mean something stay.
    expect(parseMaths("((1)/(2))^2")[0].t).toBe("group");
    expect(parseMaths("f((1)/(2))")[1].t).toBe("group");
  });
});
