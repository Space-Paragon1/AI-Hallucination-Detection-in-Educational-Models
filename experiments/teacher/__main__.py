"""Teacher-labelled real tutor answers (roadmap phase 12). See docs/teacher_study.md.

  python -m experiments.teacher import LOGS.csv [--source NAME] [--redact names.txt]
  python -m experiments.teacher generate QUESTIONS.txt --model qwen2.5-math:7b [--base-url URL] [--samples N]
  python -m experiments.teacher batch --annotators t1,t2,t3 [--overlap 2] [--size 50]
  python -m experiments.teacher build [--min-annotators 2] [--ai]
  python -m experiments.teacher status

Labels come back from the UI's "Label" tab as JSONL files; put them in data/teacher/labels/.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from experiments.evaluate import RESULTS_DIR
from experiments.teacher import gold, pool

AGREEMENT_PATH = RESULTS_DIR / "teacher_agreement.json"
AI_AGREEMENT_PATH = RESULTS_DIR / "ai_labels_agreement.json"


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(pool.REPO))
    except ValueError:
        return str(path)


def _questions(path: Path) -> list[dict]:
    if path.suffix.lower() == ".txt":
        return [{"question": line.strip()} for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return pool.read_records(path)


def _redactions(path: Path | None) -> list[str]:
    return [w for w in path.read_text(encoding="utf-8").splitlines() if w.strip()] if path else []


def cmd_import(args: argparse.Namespace) -> None:
    records, skipped = pool.records_from(pool.read_records(args.file), args.source, _redactions(args.redact))
    added = pool.add_to_pool(records)
    print(f"{len(records)} answers read ({skipped} rows without a question and an answer skipped); "
          f"{added} new -> {_rel(pool.POOL)}")


def cmd_generate(args: argparse.Namespace) -> None:
    key = os.environ.get(args.api_key_env) if args.api_key_env else None
    questions = _questions(args.file)
    claude = args.model.startswith("claude-") and not args.base_url
    base_url = args.base_url or "http://localhost:11434/v1"
    print(f"asking {args.model} at {'the Claude API' if claude else base_url} for {args.samples} answer(s) "
          f"to each of {len(questions)} questions")
    if claude:
        records = pool.generate_claude(questions, model=args.model, samples=args.samples, styles=args.styles.split(","))
    else:
        records = pool.generate(questions, base_url=base_url, model=args.model, api_key=key, samples=args.samples,
                                temperature=args.temperature)
    added = pool.add_to_pool(records)
    print(f"{len(records)} answers generated; {added} new -> {_rel(pool.POOL)}")


def cmd_batch(args: argparse.Namespace) -> None:
    written = pool.make_batches(pool.load_pool(), args.annotators.split(","), size=args.size, overlap=args.overlap, seed=args.seed)
    if not written:
        print("every answer in the pool is already in a batch")
        return
    for a, paths in written.items():
        print(f"  {a}: " + ", ".join(p.name for p in paths))
    print(f"send each teacher their files (in {_rel(pool.BATCH_DIR)}); they label them in the UI's Label tab")


def cmd_build(args: argparse.Namespace) -> None:
    summary = gold.build(min_annotators=args.min_annotators, ai=args.ai)
    path = AI_AGREEMENT_PATH if args.ai else AGREEMENT_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=1) + "\n")
    _print_summary(summary)
    print(f"agreement -> {_rel(path)}")


def _f(v: float | None) -> str:
    return "—" if v is None else f"{v:.3f}"


def _print_summary(s: dict) -> None:
    ag = s["agreement"]
    dev, test = s["gold"].values()
    print(f"labelled by {s.get('labelled_by', 'people')}: pool {s['pool']}  labelled {s['labelled_items']}  gold dev {dev}  test {test}  "
          f"adjudication queue {s['adjudication_queue']}  waiting {s['waiting_for_labels']}")
    if s["invalid_label_lines"] or s["labels_for_unknown_items"]:
        print(f"  ignored: {s['invalid_label_lines']} invalid label lines, {s['labels_for_unknown_items']} labels for answers not in the pool")
    print(f"  {ag['annotators']} annotators, {ag['labels']} labels ({ag['unsure']} unsure), {ag['items_with_2plus_labels']} answers with 2+ labels")
    wr = ag["wrong_vs_right"]
    print(f"  wrong vs right: alpha {_f(wr['alpha'])}, agreement {_f(wr['agreement'])}")
    for p in wr["pairs"]:
        print(f"    {p['pair'][0]}-{p['pair'][1]}: n {p['n']}, agreement {_f(p['agreement'])}, kappa {_f(p['kappa'])}")
    print(f"  3-way label: alpha {_f(ag['three_way']['alpha'])}; first wrong step: exact {_f(ag['first_wrong_step']['exact'])} "
          f"of {ag['first_wrong_step']['pairs']} pairs")


def cmd_status(_: argparse.Namespace) -> None:
    items = pool.load_pool()
    batched = pool.batched_ids()
    labels, _ = gold.load_labels(pool.TEACHER_DIR / "labels")
    print(f"pool {len(items)}, in batches {len(batched & {r['id'] for r in items})}, labelled {len(labels)}")
    if AGREEMENT_PATH.exists():
        print("last build:")
        _print_summary(json.loads(AGREEMENT_PATH.read_text()))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m experiments.teacher", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("import", help="add tutor answers from logs (CSV, JSONL or JSON)")
    p.add_argument("file", type=Path)
    p.add_argument("--source", default="import", help="the tutor model's name, if the file has no source column")
    p.add_argument("--redact", type=Path, help="a file of names (one per line) to replace with [name]")
    p.set_defaults(fn=cmd_import)
    p = sub.add_parser("generate", help="ask a Claude model or an OpenAI-compatible endpoint for tutor answers")
    p.add_argument("file", type=Path, help="questions: .txt (one per line), CSV or JSONL with a question column")
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", help="default: the Claude API for a claude-* model (paid, under the budget in "
                   "experiments/llm_batch.py), otherwise a local Ollama server (free)")
    p.add_argument("--api-key-env", help="name of an environment variable holding the API key, if the server needs one")
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--styles", default="steps", help=f"Claude only: comma-separated, from {', '.join(pool.STYLES)}")
    p.add_argument("--temperature", type=float, default=0.7)
    p.set_defaults(fn=cmd_generate)
    p = sub.add_parser("batch", help="split the unbatched pool into per-teacher labelling batches")
    p.add_argument("--annotators", required=True, help="comma-separated teacher codes (not names), e.g. t1,t2,t3")
    p.add_argument("--overlap", type=int, default=2, help="teachers per answer (2+ to measure agreement)")
    p.add_argument("--size", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_batch)
    p = sub.add_parser("build", help="agreement figures, adjudication queue and the teacher_dev/teacher_test splits")
    p.add_argument("--min-annotators", type=int, default=2, help="1 only for a single-teacher pilot (no agreement)")
    p.add_argument("--ai", action="store_true", help="labels given by AI models (data/teacher/ai/labels, codes ai-*): "
                   "separate ai_dev/ai_test splits, never mixed with teachers' labels")
    p.set_defaults(fn=cmd_build)
    sub.add_parser("status").set_defaults(fn=cmd_status)
    args = parser.parse_args(argv)
    try:
        args.fn(args)
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
