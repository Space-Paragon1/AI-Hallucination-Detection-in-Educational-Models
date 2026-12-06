const KEY = "hallucination-guard:history:v1";
const MAX = 50;

export function loadHistory() {
  try {
    const items = JSON.parse(localStorage.getItem(KEY) || "[]");
    return Array.isArray(items) ? items : [];
  } catch {
    return [];
  }
}

export function saveHistory(items) {
  try {
    localStorage.setItem(KEY, JSON.stringify(items.slice(0, MAX)));
  } catch {
    // Storage full or disabled: history stays in memory only.
  }
}

export function addToHistory(items, entry) {
  return [entry, ...items.filter((i) => i.id !== entry.id)].slice(0, MAX);
}
