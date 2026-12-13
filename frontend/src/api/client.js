// Thin client for the Hallucination Guard v1 API.
const BASE = (import.meta.env.VITE_API_BASE || "").replace(/\/$/, "");

export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.status = status;
  }
}

async function request(path, { method = "GET", body, signal } = {}) {
  let res;
  try {
    res = await fetch(`${BASE}${path}`, {
      method,
      signal,
      headers: body ? { "Content-Type": "application/json" } : undefined,
      body: body ? JSON.stringify(body) : undefined,
    });
  } catch (err) {
    if (err.name === "AbortError") throw err;
    throw new ApiError("Cannot reach the API. Is the backend running on port 8000?", 0);
  }
  if (!res.ok) {
    const data = await res.json().catch(() => ({}));
    const detail = Array.isArray(data.detail)
      ? data.detail.map((d) => d.msg).join("; ")
      : data.detail || res.statusText;
    throw new ApiError(detail || `Request failed (${res.status})`, res.status);
  }
  return res.json();
}

export const getHealth = (signal) => request("/health", { signal });
export const getMeta = (signal) => request("/v1/meta", { signal });

export function scoreAnswer({ question, modelAnswer, studentLevel }, signal) {
  return request("/v1/score", {
    method: "POST",
    signal,
    body: { question, model_answer: modelAnswer, student_level: studentLevel || null },
  });
}

export function scoreBatch(items, signal) {
  return request("/v1/score/batch", {
    method: "POST",
    signal,
    body: {
      items: items.map((it) => ({
        id: it.id ?? null,
        question: it.question,
        model_answer: it.model_answer,
        student_level: it.student_level || null,
      })),
    },
  });
}

export function classReport(items, signal) {
  return request("/v1/report", {
    method: "POST",
    signal,
    body: {
      items: items.map((it) => ({
        id: it.id ?? null,
        question: it.question,
        model_answer: it.model_answer,
        student_level: it.student_level || null,
        student: it.student || null,
        group: it.group || null,
      })),
    },
  });
}

export function sendFeedback({ question, modelAnswer, studentLevel, hallucinated, notes, riskShown }) {
  return request("/v1/feedback", {
    method: "POST",
    body: {
      question,
      model_answer: modelAnswer,
      student_level: studentLevel || null,
      user_label_hallucinated: hallucinated ? 1 : 0,
      notes: notes || null,
      risk_shown: riskShown ?? null,
    },
  });
}

export function scorePartial({ question, partialAnswer, studentLevel, done }, signal) {
  return request("/v1/score/partial", {
    method: "POST",
    signal,
    body: { question, partial_answer: partialAnswer, student_level: studentLevel || null, done: Boolean(done) },
  });
}
