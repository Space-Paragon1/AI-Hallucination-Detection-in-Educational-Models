"""Word problems via LLM formalization, measured (roadmap phase 13; ``backend/app/services/formalizer.py``).

For every answer whose question no symbolic verifier understands, the question is translated by a language
model ``--samples`` times, the programs are checked, and the agreement rule decides whether the translation
is used. The answers are then analysed again with it. Reported per split and family:

- ``accepted``: share of unsupported questions whose translation was accepted (and why the rest were not);
- ``coverage``: share of answers with a verdict other than ``unverified``, before and after;
- ``blocked_error``: share of hallucinated answers judged ``incorrect`` or ``flawed_reasoning``;
- ``blocked_correct``: share of correct answers judged ``incorrect`` (a wrong translation blocking a right
  answer: the cost that matters most);
- ``correct_precision``: share of ``correct`` verdicts whose answer is really correct (a wrong translation
  that agrees with a wrong answer approves it);
- a sweep over (samples used, programs that must agree), from the same samples: dev only, to choose the
  rule. Test splits are scored once per release with ``--freeze vX.Y.Z``, aggregate only.

Every model reply is kept in ``data/llm/formalize/`` (by model, prompt version and question), so a rerun costs
nothing and gives the same numbers with ``--offline``.

A Claude model is asked through the Message Batches API, under the budget in ``experiments/llm_batch.py``::

    python -m experiments.formalize_eval --split pb_dev --model claude-haiku-5-5 --limit 20   # a trial
    python -m experiments.formalize_eval --split pb_dev --model claude-haiku-5-5

Any other model needs an OpenAI-compatible endpoint (``--url``; the key is read from ``HG_FORMALIZER_API_KEY``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path

from backend.app.core.analysis import analyze, timeout_analysis
from backend.app.core.runner import AnalysisRunner
from backend.app.services.formalizer import (
    PROMPT_VERSION,
    Formalizer,
    build_messages,
    check_program,
    claude_params,
    decide,
    openai_compatible,
)
from experiments.featurize import load_rows, split_path

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "experiments" / "results"
CACHE = REPO / "data" / "llm" / "formalize"
ERROR_VERDICTS = ("incorrect", "flawed_reasoning")
SPLITS = ["pb_dev", "pb_test", "teacher_dev", "teacher_test"]
ITEM_TIMEOUT_S = 30.0
CHUNK_WAVES = 4


def _slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "-", model).strip("-")


class ReplyCache:
    """Model replies by question, one JSON line per question; append-only so a long run can be resumed."""

    def __init__(self, model: str, cache_dir: Path | None = None):
        self.path = (cache_dir or CACHE) / f"{_slug(model)}.{PROMPT_VERSION}.jsonl"
        self.replies: dict[str, list[str]] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self.replies[rec["key"]] = rec["replies"]

    @staticmethod
    def key(question: str) -> str:
        return hashlib.sha256(question.strip().encode()).hexdigest()[:16]

    def get(self, question: str) -> list[str]:
        return self.replies.get(self.key(question), [])

    def put(self, question: str, replies: list[str]) -> None:
        self.replies[self.key(question)] = replies
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": self.key(question), "replies": replies}) + "\n")


def collect(questions: list[str], formalizer: Formalizer | None, cache: ReplyCache, samples: int) -> dict[str, list[str]]:
    """``samples`` replies per question, from the cache or the model (``formalizer`` None: cache only)."""
    out: dict[str, list[str]] = {}
    t0, asked = time.time(), 0
    for i, q in enumerate(questions):
        replies = cache.get(q)
        if len(replies) < samples and formalizer is not None:
            messages = build_messages(q)
            replies = replies + [
                formalizer.complete(messages, 0.0 if k == 0 else formalizer.temperature, k) for k in range(len(replies), samples)
            ]
            cache.put(q, replies)
            asked += 1
            if asked % 10 == 0:
                rate = (time.time() - t0) / asked
                print(f"  translated {i + 1}/{len(questions)} questions ({rate:.1f}s each)", flush=True)
        if len(replies) >= samples:
            out[q] = replies[:samples]
    return out


def collect_claude(questions: list[str], model: str, cache: ReplyCache, samples: int, run_batch=None) -> None:
    """Ask for the replies the cache lacks, in one batch; a reply that failed is simply asked for next time."""
    if run_batch is None:
        from experiments.llm_batch import run_batch
    requests, owner = {}, {}
    for q in questions:
        for k in range(len(cache.get(q)), samples):
            cid = f"{cache.key(q)}-{k}"
            requests[cid] = claude_params(model, build_messages(q))
            owner[cid] = q
    replies = run_batch(requests, f"formalize {PROMPT_VERSION}")
    new: dict[str, list[str]] = {}
    for cid, q in owner.items():
        if cid in replies:
            new.setdefault(q, []).append(replies[cid]["text"])
    for q, texts in new.items():
        cache.put(q, cache.get(q) + texts)


def _run(runner: AnalysisRunner, fn, items: list[tuple], fallback) -> list:
    step = CHUNK_WAVES * runner.workers
    out: list = []
    for i in range(0, len(items), step):
        out += runner.call_many(fn, items[i:i + step], fallback)
    return out


def _verdict_metrics(records: list[dict], key: str) -> dict:
    errors = [r for r in records if r["label"] == 1]
    rights = [r for r in records if r["label"] == 0]
    correct = [r for r in records if r[key] == "correct"]
    return {
        "coverage": _share(records, lambda r: r[key] != "unverified"),
        "blocked_error": _share(errors, lambda r: r[key] in ERROR_VERDICTS),
        "blocked_correct": _share(rights, lambda r: r[key] == "incorrect"),
        "flagged_correct": _share(rights, lambda r: r[key] in ERROR_VERDICTS),
        "correct_precision": _share(correct, lambda r: r["label"] == 0),
        "n_correct_verdicts": len(correct),
    }


def _share(items: list, pred) -> float | None:
    return round(sum(1 for x in items if pred(x)) / len(items), 4) if items else None


def metrics(records: list[dict]) -> dict:
    unsupported = [r for r in records if r["status"] is not None]
    status: dict[str, int] = {}
    for r in unsupported:
        status[r["status"]] = status.get(r["status"], 0) + 1
    return {
        "n": len(records),
        "error_rate": _share(records, lambda r: r["label"] == 1),
        "n_unsupported": len(unsupported),
        "accepted": _share(unsupported, lambda r: r["status"] == "accepted"),
        "translation_status": dict(sorted(status.items())),
        "before": _verdict_metrics(records, "before"),
        "after": _verdict_metrics(records, "after"),
        "timeouts": sum(1 for r in records if r["timeout"]),
    }


def sweep(records: list[dict], checks: dict[str, list[dict]], replies: dict[str, list[str]], samples: int,
          formal_verdicts: dict[tuple[str, str], str]) -> list[dict]:
    """The agreement rule with fewer samples or a looser threshold, from the same replies (dev only)."""
    out = []
    for k in range(1, samples + 1):
        for m in range(1, k + 1):
            recs = []
            for r in records:
                verdict = r["before"]
                if r["status"] is not None and r["question"] in checks:
                    f = decide(replies[r["question"]][:k], checks[r["question"]][:k], m)
                    if f.accepted:
                        verdict = formal_verdicts.get((r["id"], f.value), r["before"])
                recs.append({**r, "after": verdict})
            out.append({"samples": k, "min_agree": m, **_verdict_metrics(recs, "after")})
    return out


def evaluate(split: str, formalizer: Formalizer | None, cache: ReplyCache, samples: int, min_agree: int,
             families: list[str] | None, workers: int = 4, claude: str | None = None, limit: int | None = None) -> dict:
    rows = [r for r in load_rows(split) if not families or r.get("family") in families]
    runner = AnalysisRunner("process", workers=workers, timeout_s=ITEM_TIMEOUT_S)
    t0 = time.time()
    try:
        base = _run(runner, analyze, [(r["question"], r["model_answer"]) for r in rows],
                    lambda q, a, reason: timeout_analysis(q, a, ITEM_TIMEOUT_S, reason))
        unsupported = sorted({r["question"] for r, a in zip(rows, base, strict=True)
                              if a.problem_kind == "unknown" and not a.problem_summary.startswith("verification ")})
        print(f"{split}: {len(rows)} answers, {len(unsupported)} unsupported questions", flush=True)
        if claude:
            # Keys are hashes, so the first ``limit`` of them are a random sample that does not depend on the data order.
            collect_claude(sorted(unsupported, key=cache.key)[:limit], claude, cache, samples)
        replies = collect(unsupported, formalizer, cache, samples)
        pairs = [(q, p) for q in replies for p in replies[q]]
        flat = _run(runner, check_program, pairs, lambda _q, _p, reason: {"status": "invalid", "error": reason})
        checks: dict[str, list[dict]] = {}
        for (q, _), c in zip(pairs, flat, strict=True):
            checks.setdefault(q, []).append(c)
        # Every answer re-analysed with every distinct value some ok program gave, so the sweep can reuse them.
        jobs, keys = [], []
        for r in rows:
            q = r["question"]
            seen: dict[str, str] = {}
            for p, c in zip(replies.get(q, []), checks.get(q, []), strict=True):
                if c["status"] == "ok" and c["value"] not in seen:
                    seen[c["value"]] = p
            for value, p in seen.items():
                jobs.append((q, r["model_answer"], {"program": p, "agree": 1, "samples": samples, "model": cache.path.stem}))
                keys.append((r["id"], value))
        formal_runs = _run(runner, analyze, jobs, lambda q, a, _f, reason: timeout_analysis(q, a, ITEM_TIMEOUT_S, reason))
    finally:
        runner.shutdown()
    formal_verdicts = {k: a.verdict for k, a in zip(keys, formal_runs, strict=True)}

    records = []
    for r, a in zip(rows, base, strict=True):
        q = r["question"]
        status = verdict = None
        if q in unsupported:
            if q in checks:
                f = decide(replies[q], checks[q], min_agree)
                status = f.status
                if f.accepted:
                    verdict = formal_verdicts.get((r["id"], f.value))
            else:
                status = "missing"  # --offline without a cached reply
        records.append({
            "id": r["id"], "question": q, "family": r.get("family") or "all", "label": int(r["label_hallucinated"]),
            "before": a.verdict, "after": verdict or a.verdict, "status": status,
            "timeout": a.problem_summary.startswith("verification "),
        })
    by_family: dict[str, list[dict]] = {}
    for rec in records:
        by_family.setdefault(rec["family"], []).append(rec)
    return {
        "split": split,
        "data_sha256": hashlib.sha256(split_path(split).read_bytes()).hexdigest()[:12],
        "model": cache.path.stem,
        "prompt_version": PROMPT_VERSION,
        "samples": samples,
        "min_agree": min_agree,
        "families": families or "all",
        "seconds": round(time.time() - t0, 1),
        "overall": metrics(records),
        "subsets": {k: metrics(v) for k, v in sorted(by_family.items())},
        "sweep": sweep(records, checks, replies, samples, formal_verdicts) if not split.endswith("test") else None,
    }


def _fmt(v) -> str:
    return "—" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", action="append", choices=SPLITS, required=True)
    parser.add_argument("--model", required=True, help="model name, e.g. qwen2.5:3b (also names the reply cache)")
    parser.add_argument("--url", help="OpenAI-compatible endpoint (for a model that is not claude-*)")
    parser.add_argument("--limit", type=int, help="Claude: ask about at most this many questions (a trial)")
    parser.add_argument("--offline", action="store_true", help="use cached replies only; never call the model")
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--min-agree", type=int, default=3)
    parser.add_argument("--family", action="append", help="only these families (default for ProcessBench: gsm8k)")
    parser.add_argument("--freeze", metavar="TAG", help="write a frozen, never-overwritten result file")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    if not 1 <= args.min_agree <= args.samples:
        parser.error("need 1 <= --min-agree <= --samples")
    claude = args.model if args.model.startswith("claude-") and not args.url and not args.offline else None
    if not args.offline and not args.url and not claude:
        parser.error("--url is required unless --offline or a claude-* model")
    if args.freeze and args.limit:
        parser.error("--freeze needs the full split, not a --limit trial")
    cache = ReplyCache(args.model)
    api_key = os.getenv("HG_FORMALIZER_API_KEY", "")
    formalizer = None if args.offline or claude else Formalizer(openai_compatible(args.url, args.model, api_key, timeout_s=300),
                                                      args.model, args.samples, args.min_agree)
    RESULTS.mkdir(parents=True, exist_ok=True)
    for split in args.split:
        families = args.family or (["gsm8k"] if split.startswith("pb_") else None)
        res = evaluate(split, formalizer, cache, args.samples, args.min_agree, families, args.workers, claude, args.limit)
        o = res["overall"]
        print(f"== {split} ({res['seconds']}s): {o['n']} answers, {o['n_unsupported']} unsupported, "
              f"translations accepted {_fmt(o['accepted'])} {o['translation_status']}")
        cols = ["coverage", "blocked_error", "blocked_correct", "flagged_correct", "correct_precision", "n_correct_verdicts"]
        print(f"{'':8}" + "".join(f"{c[:17]:>18}" for c in cols))
        for when in ("before", "after"):
            print(f"{when:8}" + "".join(f"{_fmt(o[when][c]):>18}" for c in cols))
        for s in res["sweep"] or []:
            print(f"  sweep k={s['samples']} m={s['min_agree']}: " + "  ".join(f"{c}={_fmt(s[c])}" for c in cols))
        name = f"formalize_{split}"
        (RESULTS / f"{name}.json").write_text(json.dumps(res, indent=1) + "\n")
        if args.freeze:
            path = RESULTS / f"{name}_{args.freeze}.json"
            if path.exists():
                raise SystemExit(f"{path.name} already exists; frozen results are never overwritten")
            path.write_text(json.dumps(res, indent=1) + "\n")
            print(f"frozen -> {path.relative_to(REPO)}")


if __name__ == "__main__":
    main()
