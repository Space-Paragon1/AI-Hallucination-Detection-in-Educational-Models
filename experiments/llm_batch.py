"""Paid model calls for the research scripts: Claude's Message Batches API (half price) under a hard budget.

Every batch is written to a ledger (``data/llm/ledger.jsonl``, git-ignored) before and after it runs:

- a batch is refused if what was spent so far plus the most it could cost (every reply at ``max_tokens``) is
  above the budget, so the budget cannot be exceeded, only approached;
- an interrupted run finds its open batch in the ledger and collects it instead of paying for it again.

The budget is ``HG_LLM_BUDGET_USD`` (default 2.00) over the life of the ledger. The key is
``ANTHROPIC_API_KEY``, from the environment or the git-ignored ``.env``; it is never logged.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STATE = REPO / "data" / "llm"
LEDGER = STATE / "ledger.jsonl"
DEFAULT_BUDGET_USD = 2.00

# USD per million tokens, batch price (half the standard price), prompts up to 100K tokens. Checked 2026-12-22.
BATCH_PRICES = {"claude-haiku-5-5": (0.05, 0.25)}


class BudgetError(RuntimeError):
    """The batch could cost more than what is left of the budget."""


def api_key() -> str:
    key = os.getenv("ANTHROPIC_API_KEY", "")
    env = REPO / ".env"
    if not key and env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "ANTHROPIC_API_KEY":
                key = value.strip().strip("\"'")
    if not key:
        raise SystemExit("ANTHROPIC_API_KEY is not set (environment or .env)")
    return key


def client():
    import anthropic

    return anthropic.Anthropic(api_key=api_key())


def budget_usd() -> float:
    return float(os.getenv("HG_LLM_BUDGET_USD") or DEFAULT_BUDGET_USD)


def read_ledger(path: Path | None = None) -> dict[str, dict]:
    """The latest record of every batch, by request key."""
    path = path or LEDGER
    out: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                out[rec["key"]] = {**out.get(rec["key"], {}), **rec}
    return out


def _record(rec: dict, path: Path | None = None) -> None:
    path = path or LEDGER
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def committed_usd(ledger: dict[str, dict]) -> float:
    """Spent, plus the most the still-open batches could cost."""
    return sum(r["cost_usd"] if r["status"] == "ended" else r["max_usd"] for r in ledger.values())


def max_cost_usd(requests: dict[str, dict]) -> float:
    """An upper bound: no tokenizer makes more than one token per UTF-8 byte of the request."""
    total = 0.0
    for params in requests.values():
        price_in, price_out = BATCH_PRICES[params["model"]]
        total += len(json.dumps(params, ensure_ascii=False).encode()) * price_in + params["max_tokens"] * price_out
    return total / 1e6


def usage_cost_usd(model: str, usage) -> float:
    price_in, price_out = BATCH_PRICES[model]
    # No request here uses prompt caching; cache fields are counted at the input price if they ever appear.
    tokens_in = usage.input_tokens + (getattr(usage, "cache_creation_input_tokens", 0) or 0) + (
        getattr(usage, "cache_read_input_tokens", 0) or 0)
    return (tokens_in * price_in + usage.output_tokens * price_out) / 1e6


def reply_text(message) -> str:
    """The visible text; empty when the reply was cut off or declined, so it is never read as an answer."""
    if message.stop_reason != "end_turn":
        return ""
    return "".join(b.text for b in message.content if b.type == "text")


def run_batch(requests: dict[str, dict], purpose: str, *, api=None, poll_s: float = 15.0,
              log: Callable[[str], None] = print) -> dict[str, dict]:
    """Send ``{custom_id: Messages params}``; returns ``{custom_id: {"text", "stop_reason", "output_tokens"}}``.

    Requests that errored or expired are absent (they are not billed), so the caller can ask again.
    """
    if not requests:
        return {}
    key = hashlib.sha256(json.dumps(requests, sort_keys=True).encode()).hexdigest()[:16]
    ledger = read_ledger()
    api = api or client()
    rec = ledger.get(key)
    if rec is None:
        worst, used, cap = max_cost_usd(requests), committed_usd(ledger), budget_usd()
        if used + worst > cap:
            raise BudgetError(f"{purpose}: up to ${worst:.3f} more on top of ${used:.3f} is over the ${cap:.2f} budget")
        batch = api.messages.batches.create(requests=[{"custom_id": k, "params": p} for k, p in requests.items()])
        rec = {"key": key, "batch_id": batch.id, "purpose": purpose, "n": len(requests), "max_usd": round(worst, 6),
               "status": "open", "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
        _record(rec)
        log(f"{purpose}: batch of {len(requests)} sent (at most ${worst:.3f}; ${used:.3f} used before)")
    while api.messages.batches.retrieve(rec["batch_id"]).processing_status != "ended":
        time.sleep(poll_s)
    out: dict[str, dict] = {}
    cost = 0.0
    for item in api.messages.batches.results(rec["batch_id"]):
        if item.result.type != "succeeded":
            continue
        msg = item.result.message
        cost += usage_cost_usd(requests[item.custom_id]["model"], msg.usage)
        out[item.custom_id] = {"text": reply_text(msg), "stop_reason": msg.stop_reason, "output_tokens": msg.usage.output_tokens}
    if rec["status"] != "ended":
        _record({"key": key, "status": "ended", "cost_usd": round(cost, 6), "succeeded": len(out)})
    log(f"{purpose}: {len(out)}/{len(requests)} replies, ${cost:.4f}; total ${committed_usd(read_ledger()):.4f} of ${budget_usd():.2f}")
    return out


def main() -> None:
    ledger = read_ledger()
    for r in ledger.values():
        print(f"{r['created']}  {r['purpose']:32} n={r['n']:<5} {r['status']:6} ${r.get('cost_usd', r['max_usd']):.4f}")
    print(f"total ${committed_usd(ledger):.4f} of ${budget_usd():.2f}")


if __name__ == "__main__":
    main()
