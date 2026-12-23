// Minimal RFC 4180 CSV reading/writing, plus batch-input parsing (CSV or JSON Lines).

export function toCSV(rows, columns) {
  const escape = (v) => {
    const s = v === null || v === undefined ? "" : String(v);
    return /[",\n\r]/.test(s) ? `"${s.replaceAll('"', '""')}"` : s;
  };
  return [columns.join(","), ...rows.map((r) => columns.map((c) => escape(r[c])).join(","))].join("\n");
}

export function parseCSV(text) {
  const rows = [];
  let row = [];
  let field = "";
  let quoted = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (quoted) {
      if (ch === '"' && text[i + 1] === '"') {
        field += '"';
        i++;
      } else if (ch === '"') {
        quoted = false;
      } else {
        field += ch;
      }
    } else if (ch === '"') {
      quoted = true;
    } else if (ch === ",") {
      row.push(field);
      field = "";
    } else if (ch === "\n" || ch === "\r") {
      if (ch === "\r" && text[i + 1] === "\n") i++;
      row.push(field);
      rows.push(row);
      row = [];
      field = "";
    } else {
      field += ch;
    }
  }
  if (field !== "" || row.length) {
    row.push(field);
    rows.push(row);
  }
  return rows.filter((r) => r.some((c) => c.trim() !== ""));
}

const ALIASES = {
  question: "question",
  prompt: "question",
  model_answer: "model_answer",
  answer: "model_answer",
  response: "model_answer",
  student_level: "student_level",
  level: "student_level",
  id: "id",
  student: "student",
  student_name: "student",
  learner: "student",
  group: "group",
  assignment: "group",
  lesson: "group",
  week: "group",
  class: "group",
};

/** Parse pasted/uploaded batch input. Returns { items, errors }. */
export function parseBatchInput(text) {
  const trimmed = text.trim();
  if (!trimmed) return { items: [], errors: [] };
  const errors = [];
  let records = [];
  if (trimmed.startsWith("{") || trimmed.startsWith("[")) {
    if (trimmed.startsWith("[")) {
      try {
        records = JSON.parse(trimmed);
      } catch {
        return { items: [], errors: ["This is not a valid JSON list."] };
      }
    } else {
      trimmed.split(/\r?\n/).forEach((line, i) => {
        if (!line.trim()) return;
        try {
          records.push(JSON.parse(line));
        } catch {
          errors.push(`Line ${i + 1} is not valid JSON.`);
        }
      });
    }
  } else {
    const [header, ...rest] = parseCSV(trimmed);
    const keys = header.map((h) => ALIASES[h.trim().toLowerCase()] || null);
    if (!keys.includes("question") || !keys.includes("model_answer")) {
      return { items: [], errors: ["The first line must be a header row with question and answer columns."] };
    }
    records = rest.map((cells) => Object.fromEntries(keys.map((k, i) => [k, cells[i]]).filter(([k]) => k)));
  }
  const items = [];
  records.forEach((r, i) => {
    const norm = {};
    for (const [k, v] of Object.entries(r || {})) {
      const key = ALIASES[k.toLowerCase()];
      if (key) norm[key] = typeof v === "string" ? v : v === null || v === undefined ? "" : String(v);
    }
    const missing = !norm.question?.trim() ? "question" : !norm.model_answer?.trim() ? "answer" : null;
    if (missing) {
      errors.push(`Row ${norm.id?.trim() || i + 1} has no ${missing}. Add one or remove the row.`);
      return;
    }
    items.push({ id: norm.id || String(i + 1), ...norm });
  });
  return { items, errors };
}

export function download(filename, content, type) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}
