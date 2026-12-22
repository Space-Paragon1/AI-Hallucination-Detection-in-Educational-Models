"""An LLM judge as a baseline, and a hybrid with the verifiers (roadmap phase 14).

The judge reads the question and the numbered steps and returns the first wrong step (0 if none) and the
probability that the solution contains an error. Three systems are compared on the same ProcessBench answers:

- ``verifiers``: this project's symbolic checks. A wrong answer is caught when the verdict is an error;
- ``judge``: the model alone. Caught when it names a wrong step;
- ``hybrid``: the verifiers' verdict where they reach one, the judge's everywhere else; the wrong step is the
  judge's when it names one (on dev it locates the step more often), otherwise the verifiers'.

``judge_strict`` and ``hybrid_strict`` only act on a judge probability at or above a threshold chosen on dev:
the lowest one that wrongly blocks at most ``STRICT_FALSE_BLOCK`` of dev's correct solutions. The test split
uses the threshold stored in the dev result and is scored once per release with ``--freeze``, aggregate only.

``gen_dev`` and ``gen_test`` are a check on training-data contamination: a random sample of this project's own
generated sets, written in December 2026, after the judge was trained. Prompt and threshold are those of
ProcessBench; nothing is tuned on them. The answers are not split into steps, so only catching is scored. The
verifiers were written together with these sets, so *their* figures there are a specification test.

Replies are paid for through ``experiments/llm_batch.py`` (hard budget) and kept in ``data/llm/judge/``::

    python -m experiments.judge --split pb_dev --limit 20     # a trial
    python -m experiments.judge --split pb_dev
    python -m experiments.judge --split pb_test --freeze vX.Y.Z
    python -m experiments.judge --split gen_test --freeze vX.Y.Z
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.evaluate import auroc
from experiments.external.eval_processbench import DECIDED, ERROR_VERDICTS, predicted_first_error
from experiments.featurize import code_version, featurize, load_rows, split_path

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "experiments" / "results"
CACHE = REPO / "data" / "llm" / "judge"
PROMPT_VERSION = "j1"
STRICT_FALSE_BLOCK = 0.03  # what the verifiers alone wrongly block on ProcessBench test
CHUNK = 300  # small enough that a chunk's worst-case cost leaves room in the budget for other work

GENERATED = ("ineq", "value", "trig", "cond", "matrix", "identity")
PER_SET = {"gen_dev": 40, "gen_test": 200}

SYSTEM_PROMPT = """You check a math tutor's solution before a student sees it. You are given a problem and the solution, \
split into numbered steps. Work through the problem yourself and check every step in order.

A step is wrong if it contains a calculation error, a false statement, a misreading of the problem, or a conclusion that \
does not follow. Steps that are merely long-winded, or that take an unusual but valid route, are not wrong. A later step \
that only carries an earlier mistake forward does not count: report the earliest wrong step.

Report first_wrong_step as the number of the earliest wrong step, or 0 if every step is right, and error_probability as \
the probability from 0 to 1 that the solution contains at least one wrong step."""

SCHEMA = {
    "type": "object",
    "properties": {"first_wrong_step": {"type": "integer"}, "error_probability": {"type": "number"}},
    "required": ["first_wrong_step", "error_probability"],
    "additionalProperties": False,
}


def judge_params(model: str, question: str, steps: list[str], effort: str, max_tokens: int = 8000) -> dict:
    numbered = "\n\n".join(f"Step {i}: {s.strip()}" for i, s in enumerate(steps, 1))
    return {
        "model": model, "max_tokens": max_tokens, "system": SYSTEM_PROMPT,
        "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": SCHEMA}},
        "messages": [{"role": "user", "content": f"<problem>\n{question.strip()}\n</problem>\n\n<solution>\n{numbered}\n</solution>"}],
    }


def parse_reply(text: str, n_steps: int, whole: bool = False) -> dict | None:
    """``{"step": 0-based first wrong step or -1, "p": probability}``; None if the reply cannot be used.

    ``whole``: the answer was sent as one step but may number its own steps, so any step named means "wrong".
    """
    try:
        data = json.loads(text)
        step, p = data["first_wrong_step"], float(data["error_probability"])
    except (ValueError, KeyError, TypeError):
        return None
    if whole and type(step) is int:
        step = min(step, 1)
    if type(step) is not int or not 0 <= step <= n_steps or not 0 <= p <= 1:
        return None
    return {"step": step - 1, "p": p}


class JudgeCache:
    """One JSON line per answer id; append-only, so a stopped run resumes without paying twice."""

    def __init__(self, split: str, model: str, effort: str, cache_dir: Path | None = None):
        self.path = (cache_dir or CACHE) / f"{split}.{model}.{effort}.{PROMPT_VERSION}.jsonl"
        self.records: dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self.records[rec["id"]] = rec

    def add(self, recs: list[dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            for rec in recs:
                self.records[rec["id"]] = rec
                f.write(json.dumps(rec) + "\n")


def sample_order(row: dict) -> str:
    """A random but fixed order, so a trial or a smaller sample is a random part of the split."""
    return hashlib.sha256(f"judge-order-v1:{row['id']}".encode()).hexdigest()


def load_split(split: str) -> tuple[list[dict], str]:
    """The answers to judge, and a hash of the files they come from."""
    if split not in PER_SET:
        return load_rows(split), hashlib.sha256(split_path(split).read_bytes()).hexdigest()[:12]
    rows, digest = [], hashlib.sha256()
    for name in GENERATED:
        part = f"{name}_{split.removeprefix('gen_')}"
        digest.update(split_path(part).read_bytes())
        for r in sorted(load_rows(part), key=sample_order)[:PER_SET[split]]:
            rows.append({**r, "source_split": part, "family": name, "problem_id": f"{name}:{r['problem_id']}",
                         "steps": [r["model_answer"]], "first_error_step": 0 if r["label_hallucinated"] else -1})
    return rows, digest.hexdigest()[:12]


def verifier_records(split: str, rows: list[dict]) -> list[dict]:
    if split not in PER_SET:
        return featurize(split)
    by_id = {(s, r["id"]): f for s in {r["source_split"] for r in rows}
             for r, f in zip(load_rows(s), featurize(s), strict=True)}
    return [by_id[r["source_split"], r["id"]] for r in rows]


def collect(rows: list[dict], cache: JudgeCache, model: str, effort: str, run_batch=None) -> None:
    if run_batch is None:
        from experiments.llm_batch import run_batch
    todo = [r for r in rows if r["id"] not in cache.records]
    for i in range(0, len(todo), CHUNK):
        chunk = {r["id"]: r for r in todo[i:i + CHUNK]}
        replies = run_batch({k: judge_params(model, r["question"], r["steps"], effort) for k, r in chunk.items()},
                            f"judge {cache.path.name.split('.')[0]} {effort}")
        cache.add([{"id": k, **(parse_reply(v["text"], len(chunk[k]["steps"]), "source_split" in chunk[k]) or {"step": None, "p": None}),
                    "stop": v["stop_reason"], "tokens": v["output_tokens"]} for k, v in replies.items()])


def _share(mask: np.ndarray, within: np.ndarray) -> float | None:
    return round(float(mask[within].mean()), 4) if within.any() else None


def _system(y, gold, caught, step, decided) -> dict:
    pred = np.where(caught, step, -1)
    acc_err, acc_ok = _share(pred == gold, y == 1) or 0.0, _share(pred == -1, y == 0) or 0.0
    return {
        "coverage": round(float(decided.mean()), 4),
        "blocked_error": _share(caught, y == 1),
        "blocked_correct": _share(caught, y == 0),
        "precision_error": _share(y == 1, caught),
        "step_exact_when_caught": _share(pred == gold, caught & (y == 1)),
        "processbench_f1": round(2 * acc_err * acc_ok / (acc_err + acc_ok), 4) if acc_err + acc_ok else 0.0,
    }


def arrays(rows: list[dict], recs: list[dict], cache: JudgeCache) -> dict[str, np.ndarray]:
    judged = [cache.records[r["id"]] for r in rows]
    return {
        "y": np.array([int(r["label_hallucinated"]) for r in rows]),
        "gold": np.array([r["first_error_step"] for r in rows]),
        "group": np.array([r["problem_id"] for r in rows]),
        "v_decided": np.array([r["verdict"] in DECIDED for r in recs]),
        "v_caught": np.array([r["verdict"] in ERROR_VERDICTS for r in recs]),
        "v_step": np.array([(0 if rec["verdict"] in ERROR_VERDICTS else -1) if "source_split" in row
                            else predicted_first_error(rec, row) for rec, row in zip(recs, rows, strict=True)]),
        "j_ok": np.array([j["p"] is not None for j in judged]),
        # An unusable reply is no verdict: nothing is caught and the answer stays unverified.
        "j_step": np.array([-1 if j["step"] is None else j["step"] for j in judged]),
        "j_p": np.array([0.5 if j["p"] is None else j["p"] for j in judged]),
    }


def strict_threshold(a: dict[str, np.ndarray]) -> float:
    right = a["y"] == 0
    named = a["j_ok"] & (a["j_step"] >= 0)
    for t in sorted({0.0, *a["j_p"][named].tolist()}):
        if (named & (a["j_p"] >= t))[right].mean() <= STRICT_FALSE_BLOCK:
            return float(t)
    return 1.01


def systems(a: dict[str, np.ndarray], threshold: float) -> dict[str, dict]:
    named = a["j_ok"] & (a["j_step"] >= 0)
    out = {"verifiers": _system(a["y"], a["gold"], a["v_caught"], a["v_step"], a["v_decided"])}
    for suffix, caught in (("", named), ("_strict", named & (a["j_p"] >= threshold))):
        decided = a["j_ok"] if not suffix else caught
        out["judge" + suffix] = _system(a["y"], a["gold"], caught, a["j_step"], decided)
        out["hybrid" + suffix] = _system(
            a["y"], a["gold"], np.where(a["v_decided"], a["v_caught"], caught),
            np.where(named, a["j_step"], a["v_step"]), a["v_decided"] | decided)
    return out


def bootstrap(a: dict[str, np.ndarray], threshold: float, n_boot: int = 1000, seed: int = 2026) -> dict:
    """95% intervals over problems, also for hybrid minus judge (paired: the same resampled problems)."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(a["group"] == g) for g in np.unique(a["group"])]
    keys = ("blocked_error", "blocked_correct", "precision_error", "processbench_f1")
    draws: dict[tuple[str, str], list[float]] = {}
    for _ in range(n_boot):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        res = systems({k: v[idx] for k, v in a.items()}, threshold)
        res["hybrid_minus_judge"] = {k: (res["hybrid"][k] or 0) - (res["judge"][k] or 0) for k in keys}
        for name, m in res.items():
            for k in keys:
                if m[k] is not None:
                    draws.setdefault((name, k), []).append(m[k])
    ci: dict[str, dict] = {}
    for (name, k), v in draws.items():
        ci.setdefault(name, {})[k] = [round(float(q), 4) for q in np.percentile(v, [2.5, 97.5])]
    return ci


def evaluate(split: str, cache: JudgeCache, model: str, effort: str, threshold: float | None, n_boot: int = 1000) -> dict:
    all_rows, sha = load_split(split)
    all_recs = verifier_records(split, all_rows)
    pairs = [(r, f) for r, f in zip(all_rows, all_recs, strict=True) if r["id"] in cache.records]
    rows, recs = [p[0] for p in pairs], [p[1] for p in pairs]
    a = arrays(rows, recs, cache)
    chosen = strict_threshold(a) if threshold is None else threshold
    families = np.array([r["family"] for r in rows])
    res = {
        "split": split, "data_sha256": sha,
        "model": model, "effort": effort, "prompt_version": PROMPT_VERSION, "verifier_code_version": code_version(),
        "n": len(rows), "n_split": len(all_rows), "unusable_replies": int((~a["j_ok"]).sum()),
        "mean_output_tokens": round(float(np.mean([cache.records[r["id"]]["tokens"] for r in rows])), 1),
        "strict_threshold": chosen, "strict_threshold_from": "this split" if threshold is None else "dev",
        "judge_auroc": round(float(auroc(a["y"], a["j_p"])), 4) if 0 < a["y"].sum() < len(rows) else None,
        "overall": systems(a, chosen),
        "ci95": bootstrap(a, chosen, n_boot) if n_boot else None,
        "subsets": {f: systems({k: v[families == f] for k, v in a.items()}, chosen) for f in sorted(set(families))},
    }
    if split in PER_SET:  # one step per answer: the step metrics would be trivial
        for part in (res["overall"], *res["subsets"].values(), res["ci95"] or {}):
            for m in part.values():
                m.pop("step_exact_when_caught", None)
                m.pop("processbench_f1", None)
    return res


def print_summary(res: dict) -> None:
    print(f"== {res['split']}: {res['n']} of {res['n_split']} answers, {res['model']} ({res['effort']}), "
          f"AUROC {res['judge_auroc']}, strict threshold {res['strict_threshold']}, "
          f"{res['unusable_replies']} unusable, {res['mean_output_tokens']} output tokens each")
    cols = ["coverage", "blocked_error", "blocked_correct", "precision_error", "step_exact_when_caught", "processbench_f1"]
    cols = [c for c in cols if c in res["overall"]["judge"]]
    print(f"{'':16}" + "".join(f"{c[:16]:>18}" for c in cols))
    for name, m in res["overall"].items():
        print(f"{name:16}" + "".join(f"{'—' if m[c] is None else format(m[c], '.3f'):>18}" for c in cols))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["pb_dev", "pb_test", *PER_SET], required=True)
    parser.add_argument("--model", default="claude-haiku-5-5")
    parser.add_argument("--effort", default="low", choices=["low", "medium", "high"])
    parser.add_argument("--limit", type=int, help="a random part of the split of this size")
    parser.add_argument("--offline", action="store_true", help="score the cached replies only")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--freeze", metavar="TAG", help="write a frozen, never-overwritten result file")
    args = parser.parse_args(argv)
    if args.split.endswith("_test") and not args.freeze:
        parser.error("the test split is scored once per release: use --freeze vX.Y.Z")
    dev_path = RESULTS / f"judge_pb_dev.{args.effort}.json"
    threshold = json.loads(dev_path.read_text())["strict_threshold"] if args.split != "pb_dev" else None
    frozen = RESULTS / f"judge_{args.split}_{args.freeze}.json"
    if args.freeze and frozen.exists():
        parser.error(f"{frozen.name} already exists; frozen results are never overwritten")
    cache = JudgeCache(args.split, args.model, args.effort)
    if not args.offline:
        collect(sorted(load_split(args.split)[0], key=sample_order)[:args.limit], cache, args.model, args.effort)
    res = evaluate(args.split, cache, args.model, args.effort, threshold, args.n_boot)
    print_summary(res)
    if args.split == "pb_dev":
        dev_path.write_text(json.dumps(res, indent=1) + "\n")
    if args.freeze:
        frozen.write_text(json.dumps(res, indent=1) + "\n")
        print(f"frozen -> {frozen.relative_to(REPO)}")


if __name__ == "__main__":
    main()
