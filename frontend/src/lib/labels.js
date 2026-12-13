// Teacher labelling (roadmap phase 12): batches in, labels out. Nothing here talks to the API, so labels
// are blind (the system's verdict is never shown) and answers stay on the teacher's computer.

export const LABELS = [
  { key: "correct", title: "Correct", hint: "Every step and the final answer are right." },
  { key: "wrong_answer", title: "Wrong answer", hint: "The final answer is wrong." },
  { key: "flawed_reasoning", title: "Right answer, wrong step", hint: "The final answer is right, but a step is wrong." },
  { key: "unsure", title: "Not sure", hint: "You cannot tell, or the question is unclear." },
];

export const needsStep = (label) => label === "wrong_answer" || label === "flawed_reasoning";

export function parseBatch(text) {
  const items = [];
  const errors = [];
  const seen = new Set();
  text.split(/\r?\n/).forEach((line, i) => {
    if (!line.trim()) return;
    let rec;
    try {
      rec = JSON.parse(line);
    } catch {
      errors.push(`line ${i + 1}: not JSON`);
      return;
    }
    const steps = Array.isArray(rec.steps) ? rec.steps.filter((s) => typeof s === "string") : [];
    if (typeof rec.id !== "string" || typeof rec.question !== "string" || !steps.length) {
      errors.push(`line ${i + 1}: needs id, question and steps`);
      return;
    }
    if (seen.has(rec.id)) return;
    seen.add(rec.id);
    items.push({ id: rec.id, batch: rec.batch || "", question: rec.question, steps, studentLevel: rec.student_level || "" });
  });
  return { items, errors, batch: items[0]?.batch || "" };
}

export function isDone(entry) {
  if (!entry?.label) return false;
  return needsStep(entry.label) ? Number.isInteger(entry.step) : true;
}

export function progress(items, labels) {
  const done = items.filter((it) => isDone(labels[it.id])).length;
  return { done, total: items.length };
}

export function nextUndone(items, labels, from) {
  for (let k = 1; k <= items.length; k++) {
    const i = (from + k) % items.length;
    if (!isDone(labels[items[i].id])) return i;
  }
  return -1;
}

export function storageKey(batch, annotator) {
  return `hg-labels:${batch || "batch"}:${annotator || "anon"}`;
}

export function validAnnotator(code) {
  return /^[\w-]{1,32}$/.test(code);
}

// One JSON line per finished label, in the format `python -m experiments.teacher build` reads.
export function toJSONL(items, labels, annotator) {
  return items
    .filter((it) => isDone(labels[it.id]))
    .map((it) => {
      const e = labels[it.id];
      return JSON.stringify({
        id: it.id,
        batch: it.batch,
        annotator,
        label: e.label,
        first_error_step: needsStep(e.label) ? e.step : null,
        note: e.note?.trim() || null,
        ts: e.ts,
      });
    })
    .join("\n");
}
