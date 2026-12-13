// Helpers for the live check: a tutor answer replayed as if it were being written.

// Where a step can end; the same boundaries as backend/app/core/streaming.py. The server decides what is
// complete (it also waits for brackets and $ to close), so this only says when a new check is worth asking for.
const BOUNDARY = /\n|(?<=[.!?])[ \t]|[ \t](?:->|=>|→)[ \t]|;/g;

/** End of the last step boundary in `text` (0 if there is none). */
export function lastBoundary(text) {
  let end = 0;
  for (const m of text.matchAll(BOUNDARY)) end = m.index + m[0].length;
  return end;
}

export const SPEEDS = { slow: 1, normal: 3, fast: 8 }; // characters per tick

/** The next written length: `n` advanced by one tick, never past `total`. */
export function advance(n, total, speed = "normal") {
  return Math.min(total, n + (SPEEDS[speed] || SPEEDS.normal));
}

/** The first confirmed alert and the first provisional one of a partial response. */
export function alertState(progress) {
  const alerts = progress?.alerts || [];
  return {
    confirmed: alerts.find((a) => a.confirmed) || null,
    provisional: alerts.find((a) => !a.confirmed) || null,
  };
}

/** "Checked 57 of 66 characters · 2 steps verified · 1 error" */
export function progressText(progress, written) {
  if (!progress) return written ? "Waiting for the first complete step…" : "";
  const passed = progress.steps.filter((s) => s.status === "pass").length;
  const { confirmed, provisional } = alertState(progress);
  const parts = [`Checked ${progress.checked_chars} of ${written} characters`, `${passed} step${passed === 1 ? "" : "s"} verified`];
  if (confirmed) parts.push("an error");
  else if (provisional) parts.push("a possible error");
  return parts.join(" · ");
}
