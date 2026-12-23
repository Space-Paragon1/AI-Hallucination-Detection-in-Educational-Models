// Helpers for the live check: a tutor answer replayed as if it were being written.

import { splitStep } from "./maths.js";

// Where a step can end; the same boundaries as backend/app/core/streaming.py. The server decides what is
// complete (it also waits for brackets and $ to close), so this only says when a new check is worth asking for.
const BOUNDARY = /\n|(?<=[.!?])[ \t]|[ \t](?:->|=>|→)[ \t]|;/g;

/** End of the last step boundary in `text` (0 if there is none). */
export function lastBoundary(text) {
  let end = 0;
  for (const m of text.matchAll(BOUNDARY)) end = m.index + m[0].length;
  return end;
}

/** End of the first step boundary after `from`, or the end of the text. */
export function nextBoundary(text, from) {
  for (const m of text.matchAll(BOUNDARY)) if (m.index + m[0].length > from) return m.index + m[0].length;
  return text.length;
}

export const TICK_MS = 40;
export const SPEEDS = [0.5, 1, 2];

/** Characters written per tick: a readable pace, faster for long answers so a replay stays short. */
export const paceFor = (total) => Math.max(0.6, total / 400);

/** The next written length: `n` advanced by one tick, never past `total`. May be a fraction. */
export function advance(n, total, speed = 1) {
  return Math.min(total, n + paceFor(total) * speed);
}

/** The first confirmed alert and the first provisional one of a partial response. */
export function alertState(progress) {
  const alerts = progress?.alerts || [];
  return {
    confirmed: alerts.find((a) => a.confirmed) || null,
    provisional: alerts.find((a) => !a.confirmed) || null,
  };
}

/** The step being written, in the parts a finished step has: words before the last colon, then the maths. */
export function typingParts(text) {
  const t = text.trim().replace(/(\^|\*\*|_|\\[a-zA-Z]*)$/, "");
  const m = /^([^:]*[a-zA-Z)][^:]*):\s*(\S[\s\S]*)?$/.exec(t);
  if (!m) return /^[A-Z][a-z]*$/.test(t) ? { note: t } : splitStep(t); // the start of a word, not a variable
  const rest = m[2] ? splitStep(m[2]) : {};
  return rest.maths && !rest.note ? { note: m[1], maths: rest.maths } : m[2] ? { note: m[1], text: m[2] } : { note: m[1] };
}
