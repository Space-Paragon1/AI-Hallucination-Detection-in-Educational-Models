// Maths in tutor text: find it, then turn it into a small tree that components/Maths.jsx typesets.
// Input is what tutors and the API write: plain text ("2x = 8", "d/dx[x] = 1", "sqrt(3)/2"), LaTeX between
// dollar signs, or both. The rule throughout is to show what was written: a form that could be read two
// ways ("1/2x") keeps its slash, and LaTeX this file does not know is shown as typed.

const FUNCTIONS = "arcsin|arccos|arctan|sinh|cosh|tanh|sin|cos|tan|sec|csc|cot|ln|log|exp|lim|det|max|min|gcd|lcm";
const GREEK = {
  alpha: "α", beta: "β", gamma: "γ", delta: "δ", epsilon: "ε", theta: "θ", lambda: "λ", mu: "μ", pi: "π", rho: "ρ", sigma: "σ",
  tau: "τ", phi: "φ", varphi: "φ", omega: "ω", Delta: "Δ", Sigma: "Σ", Omega: "Ω",
};
const PLAIN_GREEK = "alpha|beta|theta|pi";

/* ---------- 1. Finding the maths in a line of text ---------- */

// Two-letter words that are English (or units), not products of two variables.
const SHORT_WORDS = new Set(
  "is of to by we so it in on at or if as an be do he me my no up us go am pm vs ok hi oh km cm mm kg ft mi hr oz lb mg ml st nd rd th ie eg re".split(" "),
);
const NAMES = new RegExp(`(${FUNCTIONS})(?![a-z])|(sin|cos|tan)(?=x(?![a-z]))|(sqrt|${PLAIN_GREEK})(?![a-z])`, "gi");
const RELATION = /[=<>≤≥≠≈]|\\(?:leq?|geq?|neq?|approx|equiv)(?![a-z])/;
const OPERATOR = /[=+*/^<>≤≥≠≈±√∫∑∞→·×÷−|_]/;

function kindOf(word) {
  const core = word.replace(/^[([{"“]+/, "").replace(/[)\]}.,;:!?"”]+$/, "");
  if (!core) return /[.,;:!?]/.test(word) ? "prose" : "open";
  if (/^-?\$\d/.test(core)) return "prose"; // money
  if (/\\[a-zA-Z]/.test(core)) return "strong";
  const rest = core.replace(NAMES, "·");
  for (const [letters] of rest.matchAll(/[\p{Script=Latin}]{2,}/gu)) {
    if (/^d[a-z]$/.test(letters) && !SHORT_WORDS.has(letters)) continue;
    if (letters.length > 2 || SHORT_WORDS.has(letters.toLowerCase())) return "prose";
  }
  if (/^[-–—]$/.test(core)) return "open"; // a minus sign, or a dash between words
  if (/^[\d.,]+%?$/.test(core)) return "number";
  if (/^[aAI]$/.test(core)) return "article";
  if (/^[a-zA-Z]$/.test(core)) return "variable";
  if (OPERATOR.test(core) || /[a-zA-Zπθ∞]/.test(core) || /[()[\]]/.test(core) || /\d-|-\d/.test(core)) return "strong";
  return "prose";
}

const startsWithOperator = (word) => /^[-=+*/^<>≤≥≠≈±→·×÷−]/.test(word);
const endsWithOperator = (word) => /[-=+*/^<>≤≥≠≈±→·×÷−(,]$/.test(word);
const count = (s, chars) => [...s].filter((c) => chars.includes(c)).length;

function plainSegments(text) {
  // Words keep the spaces inside {...}, so "\frac{x + 1}{2}" outside dollar signs stays in one piece.
  const words = [...text.matchAll(/(?:\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}|\S)+/g)].map((m) => ({ s: m[0], at: m.index, end: m.index + m[0].length }));
  const out = [];
  let done = 0;
  const push = (type, src) => src && out.push({ type, src });
  const close = (run) => {
    while (run.length > 1 && kindOf(run[0].s) === "article" && !startsWithOperator(run[1].s)) run.shift();
    while (run.length > 1 && kindOf(run.at(-1).s) === "article" && !endsWithOperator(run.at(-2).s)) run.pop();
    const kinds = run.map((w) => kindOf(w.s));
    if (!kinds.includes("strong") && !kinds.includes("variable")) return;
    let from = run[0].at;
    let to = run.at(-1).end;
    let src = text.slice(from, to);
    for (let changed = true; changed; ) {
      changed = false;
      if (/[.,;:?"”]$/.test(src) || (/[)\]]$/.test(src) && count(src, "([") < count(src, ")]")) || /[-–—]$/.test(src)) {
        to--;
        changed = true;
      } else if (/^["“]/.test(src) || (/^[([]/.test(src) && count(src, "([") > count(src, ")]"))) {
        from++;
        changed = true;
      }
      src = text.slice(from, to);
    }
    if (!src.trim()) return;
    push("text", text.slice(done, from));
    push("maths", src);
    done = to;
  };
  let run = [];
  for (const w of words) {
    if (kindOf(w.s) === "prose") {
      if (run.length) close(run);
      run = [];
      continue;
    }
    run.push(w);
    if (/[.;:!?]["”]?$/.test(w.s) && !/\d!$/.test(w.s)) {
      close(run);
      run = [];
    }
  }
  if (run.length) close(run);
  push("text", text.slice(done));
  return out;
}

// $...$ as in Pandoc: no space just inside the signs, and no digit after the closing one (so prices stay prices).
const DELIMITED = /\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]|\\\(([\s\S]+?)\\\)|\$(?![\s$])((?:\\\$|[^$])*?[^\s\\$])\$(?!\d)/g;

/** Split text into [{ type: "text" | "maths", src }], in order. */
export function segment(text) {
  const s = String(text ?? "").replace(/\*\*([^*\n]+)\*\*/g, "$1");
  const parts = [];
  let last = 0;
  for (const m of s.matchAll(DELIMITED)) {
    parts.push(...plainSegments(s.slice(last, m.index)));
    parts.push({ type: "maths", src: (m[1] ?? m[2] ?? m[3] ?? m[4]).trim() });
    last = m.index + m[0].length;
  }
  parts.push(...plainSegments(s.slice(last)));
  // "x = 3 or x = -3" is one statement, not two with a word between them.
  const out = [];
  for (const p of parts) {
    const [a, b] = out.slice(-2);
    if (p.type === "maths" && b?.type === "text" && a?.type === "maths" && /^\s*,?\s*(or|and)\s+$/.test(b.src) && isRelation(a.src) && isRelation(p.src)) {
      out.splice(-2, 2, { type: "maths", src: `${a.src}${b.src}${p.src}` });
    } else out.push(p);
  }
  return out;
}

export const isRelation = (src) => RELATION.test(src);

/** A step as the design shows it: the tutor's words above, the maths they lead to below.
 * { note, maths } when the line ends in one statement; { text } when words and maths are mixed. */
export function splitStep(text) {
  const segs = segment(text.trim());
  if (!segs.some((s) => s.type === "maths")) return { note: text.trim() };
  const at = segs.findLastIndex((s) => s.type === "maths");
  const before = segs.slice(0, at);
  const after = segs.slice(at + 1).map((s) => s.src).join("");
  const lead = before.map((s) => s.src).join("").trim();
  const ends = /^[\s.,;:!]*$/.test(after);
  const single = !before.some((s) => s.type === "maths" && isRelation(s.src));
  const leadsIn = !lead || isRelation(segs[at].src) || /(:|\b(is|get|gives|equals|are))$/i.test(lead);
  if (!ends || !single || !leadsIn) return { text: text.trim() };
  const note = rebuild(before).trim().replace(/[:,]$/, "").trim();
  return note ? { note, maths: segs[at].src } : { maths: segs[at].src };
}

// Segments back to source, with delimiters where the maths needs them to be found again.
function rebuild(segs) {
  return segs.map((s) => (s.type === "maths" && /\\/.test(s.src) ? `$${s.src}$` : s.src)).join("");
}

/* ---------- 2. From maths source to a tree ---------- */

const SYMBOLS = {
  cdot: "·", times: "×", div: "÷", pm: "±", mp: "∓", le: "≤", leq: "≤", leqslant: "≤", ge: "≥", geq: "≥", geqslant: "≥", ne: "≠", neq: "≠",
  approx: "≈", equiv: "≡", to: "→", rightarrow: "→", Rightarrow: "⇒", implies: "⇒", iff: "⇔", in: "∈", cup: "∪", cap: "∩", mid: "|", lt: "<", gt: ">",
};
const PLAIN = { infty: "∞", circ: "°", ldots: "…", dots: "…", cdots: "⋯", int: "∫", sum: "∑", prod: "∏", "%": "%", $: "$", "{": "{", "}": "}", "|": "|", prime: "′" };
const SPACES = new Set([",", ";", ":", "!", " ", "quad", "qquad", "displaystyle", "left", "right", "big", "Big", "limits"]);
const TEXTUAL = new Set(["text", "textbf", "textit", "mathrm", "mathbf", "mathit", "operatorname", "mbox"]);
const OPS = "=+-−±∓<>≤≥≠≈≡→⇒⇔∈∪∩·×÷*";
const CLOSE = { "(": ")", "[": "]", "{": "}" };

class Unsupported extends Error {}

/** Index just past the bracket that closes the one at `i`, or -1. Intervals such as (0, 2] may mix brackets. */
function closing(s, i) {
  let depth = 0;
  for (let j = i; j < s.length; j++) {
    if ("([{".includes(s[j])) depth++;
    else if (")]}".includes(s[j]) && --depth === 0) return j + 1;
  }
  return -1;
}

function splitTop(s) {
  const out = [];
  let depth = 0;
  let from = 0;
  for (let j = 0; j < s.length; j++) {
    if ("([{".includes(s[j])) depth++;
    else if (")]}".includes(s[j])) depth--;
    else if (s[j] === "," && depth === 0) {
      out.push(s.slice(from, j));
      from = j + 1;
    }
  }
  return [...out, s.slice(from)].map((x) => x.trim());
}

function matrixRows(s) {
  // s is "[[1, 2], [3, 4]]"
  const rows = splitTop(s.slice(1, -1));
  if (!rows.length || !rows.every((r) => r.startsWith("[") && closing(r, 0) === r.length)) return null;
  const cells = rows.map((r) => splitTop(r.slice(1, -1)));
  return cells.every((r) => r.length === cells[0].length && r.every(Boolean)) ? cells : null;
}

class Parser {
  constructor(s, inline) {
    this.s = s;
    this.i = 0;
    this.inline = inline; // inside a power or index: fractions keep their slash
  }

  get rest() {
    return this.s.slice(this.i);
  }

  space() {
    while (/\s/.test(this.s[this.i] || "")) this.i++;
  }

  braced() {
    this.space();
    if (this.s[this.i] !== "{") {
      const one = this.s[this.i++];
      if (!one || one === "\\") throw new Unsupported();
      return one;
    }
    const end = closing(this.s, this.i);
    if (end < 0) throw new Unsupported();
    const inner = this.s.slice(this.i + 1, end - 1);
    this.i = end;
    return inner;
  }

  // One atom without what follows it: a number, a letter, a name, a bracketed group, a root, a fraction.
  atom() {
    this.space();
    const { rest } = this;
    if (!rest) return null;
    const c = rest[0];
    if (c === "\\") return this.command();
    let m = /^(?:\d{1,3}(?:,\d{3})+(?!\d)(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)/.exec(rest);
    if (m) return this.take(m[0], { t: "num", v: m[0] });
    m = new RegExp(`^(?:(${FUNCTIONS})(?![a-zA-Z])|(sin|cos|tan)(?=x(?![a-zA-Z])))`).exec(rest);
    if (m) return this.take(m[0], { t: "fn", v: m[0] });
    m = new RegExp(`^(${PLAIN_GREEK})(?![a-zA-Z])`).exec(rest);
    if (m) return this.take(m[0], { t: "sym", v: GREEK[m[0]] });
    m = /^(?:sqrt|√)\s*(?=[({])/.exec(rest);
    if (m) {
      const open = this.i + m[0].length;
      const end = closing(this.s, open);
      if (end > 0) {
        this.i = end;
        return { t: "root", c: tree(this.s.slice(open + 1, end - 1), this.inline) };
      }
    }
    if (c === "√") {
      this.i++;
      const inner = this.atom();
      return inner ? { t: "root", c: [inner] } : { t: "sym", v: "√" };
    }
    // "xsqrt(x)": a variable written against a function. "asin(" is left alone, since it can mean arcsin.
    if (new RegExp(`^(?!a(?:sin|cos|tan))[a-zA-Z](?=(?:${FUNCTIONS}|sqrt)\\()`).test(rest)) return this.take(c, { t: "var", v: c });
    m = /^(or|and|if|for|does|not|exist|undefined)(?![a-zA-Z])/.exec(rest) || /^[a-zA-Z]{3,}/.exec(rest);
    if (m) return this.take(m[0], { t: "word", v: m[0] });
    if (/[a-zA-Z]/.test(c)) return this.take(c, { t: "var", v: c });
    if ("([{".includes(c)) {
      const end = closing(this.s, this.i);
      if (end < 0) return this.take(c, { t: "open", v: c });
      const whole = this.s.slice(this.i, end);
      this.i = end;
      const rows = whole.startsWith("[[") ? matrixRows(whole) : null;
      if (rows) return { t: "matrix", open: "[", close: "]", rows: rows.map((r) => r.map((x) => tree(x, this.inline))) };
      return { t: "group", open: c, close: whole.at(-1), c: tree(whole.slice(1, -1), this.inline) };
    }
    return null;
  }

  take(src, node) {
    this.i += src.length;
    return node;
  }

  command() {
    const m = /^\\([a-zA-Z]+|[\s\S])/.exec(this.rest);
    if (!m) throw new Unsupported();
    this.i += m[0].length;
    const name = m[1];
    if (/^[dtc]?frac$/.test(name)) {
      const n = this.braced();
      const d = this.braced();
      return this.inline
        ? { t: "seq", c: [wrapped(tree(n, true)), { t: "slash" }, wrapped(tree(d, true))] }
        : { t: "frac", n: tree(n), d: tree(d) };
    }
    if (name === "sqrt") {
      this.space();
      let index = null;
      if (this.s[this.i] === "[") {
        const end = closing(this.s, this.i);
        if (end < 0) throw new Unsupported();
        index = tree(this.s.slice(this.i + 1, end - 1), true);
        this.i = end;
      }
      return { t: "root", c: tree(this.braced(), this.inline), index };
    }
    if (name === "boxed") return { t: "seq", c: tree(this.braced(), this.inline) };
    if (TEXTUAL.has(name)) return { t: "word", v: this.braced().trim() };
    if (name === "begin") {
      const kind = this.braced();
      const end = this.s.indexOf(`\\end{${kind}}`, this.i);
      const brackets = { pmatrix: "()", bmatrix: "[]", vmatrix: "||" }[kind];
      if (end < 0 || !brackets) throw new Unsupported();
      const rows = this.s.slice(this.i, end).split("\\\\").filter((r) => r.trim());
      this.i = end + `\\end{${kind}}`.length;
      return { t: "matrix", open: brackets[0], close: brackets[1], rows: rows.map((r) => r.split("&").map((x) => tree(x.trim(), this.inline))) };
    }
    if (SPACES.has(name)) {
      if (/^(left|right)$/.test(name) && this.s[this.i] === ".") this.i++;
      return this.atomOrOperator();
    }
    if (SYMBOLS[name]) return { t: "op", v: SYMBOLS[name] };
    if (GREEK[name]) return { t: "sym", v: GREEK[name] };
    if (PLAIN[name]) return { t: "sym", v: PLAIN[name] };
    if (new RegExp(`^(${FUNCTIONS})$`).test(name)) return { t: "fn", v: name };
    throw new Unsupported();
  }

  // After a spacing command: whatever comes next, or nothing at the end of the source.
  atomOrOperator() {
    this.space();
    if (this.i >= this.s.length) return { t: "seq", c: [] };
    return this.atom() || this.operator() || this.other();
  }

  operator() {
    const two = /^(<=|>=|!=|\+-|\+\/-|->|=>|\*\*)/.exec(this.rest)?.[0];
    if (two === "**") return null;
    if (two) return this.take(two, { t: "op", v: { "<=": "≤", ">=": "≥", "!=": "≠", "+-": "±", "+/-": "±", "->": "→", "=>": "⇒" }[two] });
    const c = this.s[this.i];
    if (OPS.includes(c)) return this.take(c, { t: "op", v: { "*": "·", "-": "−" }[c] || c });
    return null;
  }

  other() {
    const c = this.s[this.i++];
    if (c === ",") return { t: "comma" };
    if (c === "'" || c === "’") return { t: "sym", v: "′" };
    return { t: "sym", v: c };
  }

  // Powers, indices, primes and factorials attached to the atom before them.
  postfix(node) {
    const out = [node];
    for (;;) {
      const at = this.i;
      this.space();
      const { rest } = this;
      const m = /^(\*\*|\^|_)\s*/.exec(rest);
      if (m) {
        this.i += m[0].length;
        out.push({ t: m[1] === "_" ? "sub" : "sup", c: this.script() });
      } else if (/^['’′!](?!=)/.test(rest)) {
        out.push({ t: "sym", v: rest[0] === "!" ? "!" : "′" });
        this.i++;
      } else {
        this.i = at;
        return out;
      }
    }
  }

  script() {
    const c = this.s[this.i];
    if (c === undefined) throw new Unsupported();
    if (c === "{") return tree(this.braced(), true);
    if (c === "(") {
      const end = closing(this.s, this.i);
      if (end > 0) {
        const inner = this.s.slice(this.i + 1, end - 1);
        this.i = end;
        return tree(inner, true);
      }
    }
    const sign = /^[-−+]/.exec(this.rest)?.[0];
    if (sign) this.i++;
    const inner = new Parser(this.s, true);
    inner.i = this.i;
    const node = inner.atom();
    if (!node) throw new Unsupported();
    this.i = inner.i;
    return sign ? [{ t: "op", v: sign === "+" ? "+" : "−", unary: true }, node] : [node];
  }

  parse() {
    const out = [];
    for (;;) {
      this.space();
      if (this.i >= this.s.length) return out;
      const d = /^d\/(d[a-zA-Z])(?![a-zA-Z])/.exec(this.rest) || /^(d[a-zA-Z])\/(d[a-zA-Z])(?![a-zA-Z])/.exec(this.rest);
      if (d && !this.inline) {
        this.i += d[0].length;
        const [top, bottom] = d[0].split("/");
        out.push({ t: "frac", n: tree(top), d: tree(bottom) });
        continue;
      }
      if (this.s[this.i] === "/") {
        this.i++;
        this.slash(out);
        continue;
      }
      const node = this.atom();
      if (node) {
        const nodes = node.t === "op" ? [this.signed(node, out)] : this.postfix(node);
        // The fraction bar already groups, so "((a)/(b))", as the API writes LaTeX back, needs no brackets.
        const alone = nodes.length === 1 && (!out.length || out.at(-1).t === "op") && /^\s*($|[-+*=<>≤≥≠·×−])/.test(this.rest);
        const inner = alone ? unwrapped(nodes) : nodes;
        out.push(...(inner.length === 1 && inner[0].t === "frac" ? inner : nodes));
        continue;
      }
      const op = this.operator();
      if (op) out.push(this.signed(op, out));
      else out.push(...this.postfix(this.other()));
    }
  }

  signed(op, out) {
    const prev = out.at(-1);
    const unary = "+−±∓".includes(op.v) && (!prev || ["op", "comma", "open", "word", "slash"].includes(prev.t));
    return unary ? { ...op, unary: true } : op;
  }

  // a/b becomes a built-up fraction only where the bottom is clearly one thing: in "1/2x" it is not.
  slash(out) {
    const keep = () => out.push({ t: "slash" });
    if (this.inline) return keep();
    let from = out.length;
    while (from > 0 && ["num", "var", "sym", "sup", "sub", "group", "root", "frac", "fn", "seq"].includes(out[from - 1].t)) from--;
    const top = out.slice(from);
    const bare = top.some((n, k) => n.t === "fn" && !fnApplied(top, k));
    if (!top.length || bare) return keep();
    const at = this.i;
    const first = this.atom();
    if (!first || ["op", "open", "word"].includes(first.t)) {
      this.i = at;
      return keep();
    }
    const bottom = this.postfix(first);
    if (first.t === "fn") {
      const arg = this.atom();
      if (arg?.t !== "group") {
        this.i = at;
        return keep();
      }
      bottom.push(...this.postfix(arg));
    }
    this.space();
    if (/^[a-zA-Z0-9([{√\\]/.test(this.rest) && !/^(or|and)(?![a-zA-Z])/.test(this.rest)) {
      this.i = at;
      return keep();
    }
    out.splice(from, top.length, { t: "frac", n: unwrapped(top), d: unwrapped(bottom) });
    return undefined;
  }
}

const fnApplied = (nodes, k) => {
  let j = k + 1;
  while (["sup", "sub"].includes(nodes[j]?.t)) j++;
  return nodes[j]?.t === "group";
};
const unwrapped = (nodes) => (nodes.length === 1 && nodes[0].t === "group" && nodes[0].open === "(" && nodes[0].close === ")" ? nodes[0].c : nodes);
const wrapped = (nodes) => (nodes.length === 1 ? nodes[0] : { t: "group", open: "(", close: ")", c: nodes });

function tree(src, inline = false) {
  return new Parser(src, inline).parse();
}

/** The tree for one piece of maths, or null when it uses LaTeX this file does not know. */
export function parseMaths(src) {
  try {
    return tree(src);
  } catch (e) {
    if (e instanceof Unsupported) return null;
    throw e;
  }
}

/* ---------- 3. For screen readers and for sizing ---------- */

/** The maths in words that a screen reader can say. */
export function spoken(src) {
  return src
    .replace(/\\[dt]?frac\{((?:[^{}]|\{[^{}]*\})*)\}\{((?:[^{}]|\{[^{}]*\})*)\}/g, "($1) over ($2)")
    .replace(/\\sqrt\{([^{}]*)\}|sqrt\(([^()]*)\)/g, (_, a, b) => `square root of (${a ?? b})`)
    .replace(/\\(?:left|right|displaystyle|[,;:! ])/g, " ")
    .replace(/<=|\\leq?(?![a-z])|≤/g, " is less than or equal to ")
    .replace(/>=|\\geq?(?![a-z])|≥/g, " is greater than or equal to ")
    .replace(/\\(?:to|rightarrow)(?![a-z])|->/g, " goes to ")
    .replace(/\\int(?![a-z])|∫/g, " integral of ")
    .replace(/\\(?:cdot|times)(?![a-z])|(?<!\*)\*(?!\*)/g, " times ")
    .replace(/\^\{?2\}?(?!\d)/g, " squared")
    .replace(/\^\{?3\}?(?!\d)/g, " cubed")
    .replace(/\^/g, " to the power ")
    .replace(/\\([a-zA-Z]+)/g, "$1")
    .replace(/[{}]/g, " ")
    .replace(/(?<=^|[=(,<>]\s*)[-−](?=\S)/g, "negative ")
    .replace(/\s-\s/g, " minus ")
    .replace(/\s+/g, " ")
    .trim();
}

/** Roughly how many characters wide the maths is once typeset; picks the type size. */
export function widthOf(src) {
  return src
    .replace(/\\[dt]?frac\{((?:[^{}]|\{[^{}]*\})*)\}\{((?:[^{}]|\{[^{}]*\})*)\}/g, (_, a, b) => (a.length > b.length ? a : b))
    .replace(/\\[a-zA-Z]+/g, "x")
    .replace(/[{}^_\s$]/g, "").length;
}
