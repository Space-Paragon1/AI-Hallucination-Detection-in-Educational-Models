"""Render ``docs/results.md`` and its figures from ``experiments/results/*.json``.

Headline numbers come from ``metrics_frozen_v1.0.0.json``: the first and only evaluation of
the held-out splits before any change was made in response to them. ``metrics.json`` is the
current code; where it differs, both are shown and labelled.

The ProcessBench section reads only the frozen ``processbench_pb_test_v*.json`` files (one held-out
run per release; see ``experiments/external/eval_processbench.py``). It is omitted when none exist.

Run: ``python -m experiments.report``
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.featurize import REPO

RESULTS = REPO / "experiments" / "results"
DOCS = REPO / "docs"
ASSETS = DOCS / "assets"

# Validated categorical slots (light surface); every figure also has a table view in results.md.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"

LABELS = {
    "legacy_v02": "v0.2 (previous system)",
    "text_only": "Text-only classifier",
    "final_answer_only": "Final-answer check only",
    "verifiers_only": "Verifiers only (no model)",
    "model_only": "Model only (no bounds)",
    "hybrid": "v1 hybrid (deployed)",
}
SPLIT_LABELS = {
    "test": "Test (in-distribution, unseen problems)",
    "test_ood": "Test-OOD (unseen families + style)",
    "challenge": "Challenge (hand-written tutor answers)",
}


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.xaxis.label.set_color(TEXT_2)
    ax.yaxis.label.set_color(TEXT_2)


def fig_rates(m: dict, path: Path) -> None:
    """Catch rate vs false-block rate at the block threshold, per system, per split."""
    splits = ["test_ood", "challenge"]
    systems = list(LABELS)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    y = np.arange(len(systems))
    h = 0.36
    for ax, split in zip(axes, splits, strict=True):
        sm = m["splits"][split]["systems"]
        for offset, key, color, name in ((-h / 2 - 0.01, "catch_block", BLUE, "Hallucinations blocked"), (h / 2 + 0.01, "false_block", ORANGE, "Correct answers blocked")):
            vals = np.array([sm[s]["point"][key] for s in systems])
            lo = np.array([sm[s]["ci95"][key][0] for s in systems])
            hi = np.array([sm[s]["ci95"][key][1] for s in systems])
            ax.barh(y + offset, vals, height=h, color=color, label=name, edgecolor="white", linewidth=2)
            ax.errorbar(vals, y + offset, xerr=[vals - lo, hi - vals], fmt="none", ecolor=TEXT_2, elinewidth=1, capsize=2)
            for i, s in enumerate(systems):
                if s in ("hybrid", "legacy_v02"):
                    ax.text(min(hi[i] + 0.02, 1.02), y[i] + offset, f"{vals[i]:.0%}", va="center", fontsize=8, color=TEXT)
        ax.set_xlim(0, 1.12)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_title(SPLIT_LABELS[split], fontsize=10, color=TEXT, loc="left")
        _style(ax)
    axes[0].set_yticks(y, [LABELS[s] for s in systems])
    axes[0].invert_yaxis()
    handles, names = axes[0].get_legend_handles_labels()
    fig.suptitle("Share of answers blocked at the deployed threshold (95% cluster-bootstrap CI)", fontsize=11, color=TEXT, x=0.01, y=0.99, ha="left")
    fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0.005, 0.955), ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def _reliability(pred_rows: list[dict], system: str, bins: int = 10) -> tuple[list[float], list[float], list[int]]:
    p = np.array([r[system] for r in pred_rows])
    y = np.array([r["label"] for r in pred_rows])
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    xs, ys, ns = [], [], []
    for b in range(bins):
        mask = idx == b
        if mask.sum() >= 5:
            xs.append(float(p[mask].mean()))
            ys.append(float(y[mask].mean()))
            ns.append(int(mask.sum()))
    return xs, ys, ns


def fig_reliability(pred_dir: Path, path: Path) -> None:
    rows: list[dict] = []
    for split in ("test", "test_ood", "challenge"):
        with (pred_dir / f"{split}.jsonl").open() as f:
            rows.extend(json.loads(line) for line in f)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot([0, 1], [0, 1], color=TEXT_2, linewidth=1, linestyle=(0, (4, 3)), label="Perfect calibration")
    for system, color, marker in (("hybrid", BLUE, "o"), ("legacy_v02", ORANGE, "s"), ("text_only", AQUA, "D")):
        xs, ys, _ = _reliability(rows, system)
        ax.plot(xs, ys, color=color, linewidth=2, marker=marker, markersize=6, markeredgecolor="white", markeredgewidth=1.5, label=LABELS[system])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted risk (bin mean)")
    ax.set_ylabel("Observed share hallucinated")
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.set_title(f"Reliability, all held-out data pooled (n={len(rows)})", fontsize=10, color=TEXT, loc="left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def fig_error_types(m: dict, path: Path) -> None:
    bd = m["splits"]["test_ood"]["breakdown"]
    types = [t for t, v in bd["hybrid"]["error_type"].items() if t != "none" and v["n_hallucinated"] >= 10]
    types.sort(key=lambda t: bd["legacy_v02"]["error_type"][t]["catch_block"])
    y = np.arange(len(types))
    h = 0.38
    fig, ax = plt.subplots(figsize=(7.5, 0.34 * len(types) + 1.4))
    for offset, system, color in ((h / 2 + 0.01, "hybrid", BLUE), (-h / 2 - 0.01, "legacy_v02", ORANGE)):
        vals = [bd[system]["error_type"][t]["catch_block"] for t in types]
        ax.barh(y + offset, vals, height=h, color=color, label=LABELS[system], edgecolor="white", linewidth=2)
    ax.set_yticks(y, [f"{t.replace('_', ' ')} (n={bd['hybrid']['error_type'][t]['n_hallucinated']})" for t in types])
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    ax.set_title("Hallucinations blocked, by error type (Test-OOD)", fontsize=10, color=TEXT, loc="left", pad=22)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------- markdown


def _pct(v: float | None) -> str:
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{100 * v:.1f}%"


def _ci(ci: list[float], pct: bool = True) -> str:
    return f"[{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]" if pct else f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def table(split_m: dict) -> str:
    out = [
        "| System | AUROC [95% CI] | Blocked: hallucinated [CI] | Blocked: correct [CI] | Flagged: correct | ECE | Brier |",
        "|---|---|---|---|---|---|---|",
    ]
    for s in LABELS:
        p, ci = split_m["systems"][s]["point"], split_m["systems"][s]["ci95"]
        name = f"**{LABELS[s]}**" if s == "hybrid" else LABELS[s]
        out.append(
            f"| {name} | {p['auroc']:.3f} {_ci(ci['auroc'], pct=False)} | {_pct(p['catch_block'])} {_ci(ci['catch_block'])} | "
            f"{_pct(p['false_block'])} {_ci(ci['false_block'])} | {_pct(p['false_flag'])} | {p['ece']:.3f} | {p['brier']:.3f} |"
        )
    return "\n".join(out)


def breakdown_table(split_m: dict, key: str) -> str:
    h, lg = split_m["breakdown"]["hybrid"][key], split_m["breakdown"]["legacy_v02"][key]
    out = [f"| {key.replace('_', ' ')} | n | blocked (v1) | blocked (v0.2) | correct blocked (v1) | correct blocked (v0.2) |", "|---|---|---|---|---|---|"]
    for g in h:
        out.append(
            f"| {g} | {h[g]['n']} | {_pct(h[g]['catch_block'])} | {_pct(lg[g]['catch_block'])} | {_pct(h[g]['false_block'])} | {_pct(lg[g]['false_block'])} |"
        )
    return "\n".join(out)


def _version_key(path: Path) -> tuple[int, ...]:
    tag = path.stem.rsplit("_v", 1)[1]
    return tuple(int(p) for p in tag.split(".") if p.isdigit())


def load_processbench() -> list[tuple[str, dict]]:
    """Frozen held-out ProcessBench runs, oldest first."""
    paths = sorted(RESULTS.glob("processbench_pb_test_v*.json"), key=_version_key)
    return [(p.stem.rsplit("_v", 1)[1], json.loads(p.read_text())) for p in paths]


def processbench_section(runs: list[tuple[str, dict]]) -> list[str]:
    if not runs:
        return []
    tag, last = runs[-1]
    o = last["overall"]
    v = o["verdicts"]
    lines = [
        "## Real LLM solutions: ProcessBench (held-out)",
        "",
        "[ProcessBench](https://huggingface.co/datasets/Qwen/ProcessBench) (Zheng et al., 2024; Apache-2.0) has 3,400",
        "solutions written by real LLMs to GSM8K, MATH, OlympiadBench and Omni-MATH problems. Experts labelled the",
        "earliest wrong step of each. It is split by problem: 30% *dev* (961 solutions), used for error analysis and,",
        "since v1.4.0, to train the review model that orders unverified answers, and",
        f"70% *test* ({o['n']:,} solutions, {o['n_problems']:,} problems), scored once per release and frozen. Unlike",
        "HG-Bench, most of these problems are outside the verifiers' scope, so this shows what the guard does on the",
        "real distribution, not on the problems it was built for. Reproduce with `make processbench eval-real`.",
        "",
        "| Release | Covered | Error verdicts that are right | Errors blocked [CI] | Correct solutions blocked [CI] | Correct solutions sent to review or blocked | AUROC [CI] | ProcessBench F1 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for t, r in runs:
        p, ci = r["overall"], r["overall"]["ci95"]
        lines.append(
            f"| v{t} | {_pct(p['coverage'])} | {_pct(p['precision_error_verdict'])} | {_pct(p['blocked_error'])} {_ci(ci['blocked_error'])} | "
            f"{_pct(p['blocked_correct'])} {_ci(ci['blocked_correct'])} | {_pct(p['flagged_correct'])} | "
            f"{p['auroc']:.3f} {_ci(ci['auroc'], pct=False)} | {p['processbench_f1']:.3f} |"
        )
    n_err = sum(c["error"] for c in v.values())
    n_ok = sum(c["correct"] for c in v.values())
    lines += [
        "",
        f"Verdicts of v{tag} (rows) against the expert label (columns):",
        "",
        "| Verdict | Has an error | Correct |",
        "|---|---|---|",
    ]
    for name in ("correct", "incorrect", "flawed_reasoning", "unverified"):
        c = v.get(name, {"error": 0, "correct": 0})
        lines.append(f"| `{name}` | {c['error']} | {c['correct']} |")
    lines += [
        f"| total | {n_err} | {n_ok} |",
        "",
        "| Source | n | Covered | Error verdicts that are right | Errors blocked | Correct solutions blocked | AUROC |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, s in last["subsets"].items():
        prec = _pct(s["precision_error_verdict"]) if s["precision_error_verdict"] is not None else "n/a"
        lines.append(
            f"| {name} | {s['n']} | {_pct(s['coverage'])} | {prec} | {_pct(s['blocked_error'])} | {_pct(s['blocked_correct'])} | {s['auroc']:.3f} |"
        )
    n_ok, n_wrong_ok = v["correct"]["correct"], v["correct"]["error"]
    if n_wrong_ok == 0:
        approvals = [f"  It blocks {_pct(o['blocked_correct'])} of correct solutions. A `correct` verdict was never given to a wrong solution",
                     f"  ({n_ok} of {n_ok + n_wrong_ok})."]
    else:
        approvals = [
            f"  It blocks {_pct(o['blocked_correct'])} of correct solutions. {n_wrong_ok} of {n_ok + n_wrong_ok} `correct` verdicts went to a",
            "  solution with an error. Its final answer matched the computed value, so the error is most likely in a step",
            "  (test solutions are not inspected): ProcessBench counts any wrong step, and the step checks only find",
            "  steps they can prove false.",
        ]
    lines += [
        "",
        "How to read it:",
        "",
        f"- **When the guard says a solution is wrong, it usually is** ({_pct(o['precision_error_verdict'])} of error verdicts).",
        *approvals,
        f"- **It catches few errors** ({_pct(o['blocked_error'])}). Most errors in competition math are in reasoning the verifiers",
        "  cannot check (counting arguments, geometry, case analysis, proofs). Those solutions come back `unverified`.",
        f"- **Almost every correct solution goes to review** ({_pct(o['flagged_correct'])}), because the guard can rarely prove a",
        "  competition solution right. In a deployment that is review load, not a wrong approval.",
        *_ranking_lines(runs),
        "- **ProcessBench F1 is low by design.** The metric rewards locating the first error in every solution. Step-level",
        "  judges (PRMs, LLM critics) attempt every step; this system only judges steps it can prove and abstains otherwise.",
        "",
    ]
    if len(runs) > 1:
        first_tag, first = runs[0]
        lines += [
            f"**Why v{first_tag} blocked more errors.** It also blocked {_pct(first['overall']['blocked_correct'])} of correct",
            "solutions. The risk model pushed unfamiliar text to about 0.8, so most `unverified` solutions were blocked, right or",
            "wrong alike: that is blocking at random, not detection. Since v1.1.0 an `unverified` solution always goes to review",
            "and is never blocked, so \"blocked\" now means the verifiers found a specific error.",
            "",
        ]
        lines += [
            "**What changed in each release.** Every change was made on dev only, and test was scored once afterwards.",
            "",
            "| Release | Change | dev: error verdicts right | dev: correct blocked | test: error verdicts right | test: correct blocked |",
            "|---|---|---|---|---|---|",
        ]
        for (prev_tag, _), (cur_tag, cur) in itertools.pairwise(runs):
            dev = {t: RESULTS / f"processbench_pb_dev_v{t}.json" for t in (prev_tag, cur_tag)}
            if not all(p.exists() for p in dev.values()):
                continue
            d0, d1 = (json.loads(dev[t].read_text())["overall"] for t in (prev_tag, cur_tag))
            t0 = dict(runs)[prev_tag]["overall"]
            t1 = cur["overall"]
            lines.append(
                f"| v{cur_tag} | {RELEASE_CHANGES.get(cur_tag, '')} | {_pct(d0['precision_error_verdict'])} → {_pct(d1['precision_error_verdict'])} "
                f"| {_pct(d0['blocked_correct'])} → {_pct(d1['blocked_correct'])} | {_pct(t0['precision_error_verdict'])} → "
                f"{_pct(t1['precision_error_verdict'])} | {_pct(t0['blocked_correct'])} → {_pct(t1['blocked_correct'])} |"
            )
        lines += [
            "",
            f"Test is below dev ({_pct(o['precision_error_verdict'])} of error verdicts right and {_pct(o['blocked_correct'])} of correct",
            "solutions blocked in the latest release, against perfect dev numbers): that gap is the cost of tuning on dev,",
            "and is why test is kept separate.",
            "",
        ]
    return lines


def _ranking_lines(runs: list[tuple[str, dict]]) -> list[str]:
    run = runs[-1][1]
    auroc = run["overall"]["auroc"]
    if auroc is None or auroc < 0.62:
        return [
            "- **The risk score barely ranks unverified solutions** (AUROC close to 0.5). The text features were learned on",
            "  synthetic answers and do not transfer; the verdict, not the score, carries the signal here.",
        ]
    before = next(((t, r["overall"]["auroc"]) for t, r in reversed(runs[:-1]) if r["overall"]["auroc"] is not None), None)
    change = f", from {before[1]:.3f} in v{before[0]}" if before else ""
    return [
        f"- **The score orders the answers the verifiers cannot decide** (AUROC {auroc:.3f}{change}). Since v1.4.0 a review",
        "  model trained on dev solutions places each unverified answer inside the review band by how likely it is to be",
        "  wrong, so the review queue starts with the likeliest errors. No verdict or action changes. Its signals are",
        "  plain: long answers, no stated final answer, emphatic or self-correcting language, and little checkable math.",
    ]


RELEASE_CHANGES = {
    "1.1.0": "Scope gate (a problem is claimed only if the verifier models all of its conditions); arithmetic checks "
    "in any problem, with guards for prose, tested hypotheses and lines marked false; factorial, binomial, gcd, lcm, "
    "floor and ceiling notation; unverified never blocked",
    "1.2.0": "Inequality verifier (no ProcessBench dev problem is in its scope); integer division exempt only with "
    "whole-count wording; \"not correct\" read as disowning a line; limits written \"lim x → a of f(x)\"",
    "1.4.0": "Review model: unverified answers are ordered inside the review band by a model trained on ProcessBench "
    "dev (no verdict or action changes); reasons follow the side of the average a feature is on; batch view sorts by risk",
    "1.6.0": "Class report for teachers (POST /v1/report and a dashboard tab): topics, kinds of mistake, students, "
    "assignments and a review queue; kinds of mistake on every score; a general solution written \"…, k an integer\" "
    "is read",
    "1.5.0": "Trigonometric equations (solutions on an interval or the general solution, radians or degrees, "
    "families such as π/6 + 2kπ compared as periodic sets), systems of inequalities, integer conditions (the smallest "
    "integer, how many integers, their sum); arithmetic with degrees; a superset step must keep the solution's boundary",
    "1.11.0": "School questions: sums and counts over a range, arithmetic and geometric sequences, number bases, a "
    "trigonometric value from a quadrant, k-letter words; factoring must be complete and a rationalized answer must have no "
    "root below",
    "1.10.1": "A plain log is read as base 10 or natural, whichever the question means (natural in calculus, base 10 elsewhere; "
    "an answer right in only the unlikely reading goes to a person); log(100) = 2 used to be judged incorrect",
    "1.10.0": "Word problems (roadmap phase 13): a language model translates the question into a small program that the "
    "system runs; used only if it invents no number and every translation agrees; optional and off by default (no verdict "
    "changes when it is off)",
    "1.9.1": "Logarithm bases typed without an underscore (log2(8), log3 81), as a subscript or after a coefficient "
    "(2log_2(x)) are read as bases; log3(81) used to be read as 81 ln 3, so correct answers were judged incorrect",
    "1.9.0": "Teacher labelling (roadmap phase 12): import or generate real tutor answers, blind per-teacher "
    "batches, a Label tab, inter-annotator agreement, adjudication and teacher_dev/teacher_test splits; no labels "
    "collected yet (no verdict changes)",
    "1.8.0": "Streaming verification: POST /v1/score/partial and the /v1/stream WebSocket check each step as "
    "soon as it is complete and recommend stopping the generation at a confirmed wrong step; a Live check tab "
    "(no verdict changes)",
    "1.7.0": "Matrices (products, determinants, inverses, transposes, traces, powers, linear combinations, "
    "eigenvalues; undefined products and singular inverses) with named misconceptions; proofs of identities "
    "(every link must be an identity and the chain must join the two sides; slips such as a power of a sum are named "
    "with a counterexample)",
    "1.3.0": "Value problems (gcd, remainders, digits, divisors, goals over solutions, function values, extreme values, "
    "plain counting) with step checks; gcd/lcm of any number of integers; LaTeX shorthand (\\frac12, \\log_2 8); "
    "a true identity is no longer read as an equation step",
}


def load_inequality() -> list[tuple[str, dict]]:
    """Frozen held-out inequality runs (`inequality_ineq_test_v*.json`), oldest release first."""
    paths = sorted(RESULTS.glob("inequality_ineq_test_v*.json"), key=_version_key)
    return [(p.stem.rsplit("_v", 1)[1], json.loads(p.read_text())) for p in paths]


INEQ_ERRORS = {
    "no_flip": "dividing by a negative without reversing the sign",
    "flip_positive": "reversing the sign when dividing by a positive",
    "sign_error / arithmetic_slip": "a wrong term moved or a wrong quotient",
    "endpoint_error": "an endpoint included or excluded wrongly",
    "one_side_only / one_case": "solving one half of a compound or one case of |·|",
    "wrong_connective / wrong_region": "\"and\" for \"or\", or the inside for the outside",
    "factoring_error": "factoring a quadratic wrongly",
    "final_transcription": "a correct derivation copied out wrongly",
    "invalid_step_correct_final": "a wrong step with a right final answer",
}


def inequality_section(runs: list[tuple[str, dict]]) -> list[str]:
    if not runs:
        return []
    run = runs[-1][1]
    o = run["overall"]
    lines = [
        "## Inequalities",
        "",
        f"Added in v{runs[0][0]}. Solutions are exact sets over the reals (`sympy.solveset`), and a claim is compared",
        "endpoint by endpoint, so the feedback names the mistake (a reversed sign, an endpoint that should be",
        "excluded). Claims may be relations, compounds, unions with \"or\" or ∪, interval notation, \"no solution\"",
        "or \"all real numbers (except c)\". A step in a linear inequality must keep the solution set exactly; in a",
        "compound, absolute-value or quadratic problem a step may be one case (a subset) or one half (a superset),",
        "and only a step that is neither is wrong.",
        "",
        f"**Evaluation set.** `data/inequalities/` ({o['n']} test answers from {o['n_problems']} problems; dev is separate",
        "and disjoint by question). Linear, compound, absolute-value and quadratic families, with errors that model",
        "known misconceptions:",
        "",
        *[f"- `{k}`: {v}" for k, v in INEQ_ERRORS.items()],
        "",
        "| Family | n | Coverage | Error verdicts right | Errors blocked | Correct blocked |",
        "|---|---|---|---|---|---|",
    ]
    for name, s in run["subsets"].items():
        lines.append(
            f"| {name.replace('_inequality', '')} | {s['n']} | {_pct(s['coverage'])} | {_pct(s['precision_error_verdict'])} "
            f"| {_pct(s['blocked_error'])} | {_pct(s['blocked_correct'])} |"
        )
    lines.append(
        f"| **all** | {o['n']} | {_pct(o['coverage'])} | {_pct(o['precision_error_verdict'])} | {_pct(o['blocked_error'])} "
        f"| {_pct(o['blocked_correct'])} |"
    )
    lines += [
        "",
        f"Scored once with model `{run['model_version']}`. **Read this as a specification test, not an accuracy",
        "estimate.** The generator and the verifier were written together and both were fixed on dev until dev was",
        "perfect, so the test split shows that the verifier handles the forms and mistakes it was designed for, on",
        "unseen numbers and phrasings. Real tutors write inequalities in ways this generator does not, and no",
        "ProcessBench dev problem is a plain one-variable inequality, so real-world coverage is still unmeasured.",
        "",
    ]
    return lines


def load_value() -> list[tuple[str, dict]]:
    """Frozen held-out value-problem runs (`value_value_test_v*.json`), oldest release first."""
    paths = sorted(RESULTS.glob("value_value_test_v*.json"), key=_version_key)
    return [(p.stem.rsplit("_v", 1)[1], json.loads(p.read_text())) for p in paths]


VALUE_ERRORS = {
    "swapped / product / common_not_greatest / factor_slip": "gcd for lcm and back, a*b as the lcm, a common factor that is not the greatest",
    "cycle_off_by_one / exponent_mod_wrong": "the wrong place in a cycle of powers, the exponent reduced by the wrong number",
    "no_plus_one / sum_instead / double_count / include_one": "divisor-count and prime-factor slips",
    "root_sign / one_root / vieta_sign / signed_difference / divide_by_x": "goals over the solutions of an equation",
    "solve_sign / answer_x / pair_slip / pair_sum": "the value of an expression, or x answered instead",
    "negative_square / coefficient_squared / order_swapped / product_instead": "function values and compositions",
    "vertex_sign / x_instead": "the vertex at -h, the x-coordinate given instead of the extreme value",
    "no_division / partial_division / circle_as_row / circle_halved / order_matters / order_ignored / with_repetition":
        "counting: repeated letters, circles, order",
    "final_transcription": "a correct derivation copied out wrongly",
    "invalid_step_correct_final": "a wrong step with a right final answer",
}


def value_section(runs: list[tuple[str, dict]]) -> list[str]:
    if not runs:
        return []
    run = runs[-1][1]
    o = run["overall"]
    lines = [
        "## Value problems",
        "",
        f"Added in v{runs[0][0]}. Many questions ask for one number derived from what they state: a gcd, a remainder, the sum",
        "of the solutions of an equation, f(g(2)), the minimum of a quadratic, the arrangements of a word's letters.",
        "The value is computed exactly (integer arithmetic for number theory, with size limits; SymPy otherwise) and",
        "the tutor's final number is compared with it. A question is claimed only if every prose word belongs to the",
        "recognised pattern, so \"the sum of the *positive* solutions\" is not read as \"the sum of the solutions\", and",
        "ambiguous readings (repeated or complex roots, a circle without saying whether rotations count) are left",
        "unverified. Steps are checked too: every relation among the unknowns must hold at a solution of the",
        "question's equations, and every rewrite of an expression being optimised must equal it.",
        "",
        f"**Evaluation set.** `data/values/` ({o['n']} test answers from {o['n_problems']} problems; dev is separate and",
        "disjoint by question). Eight families, with errors that model known misconceptions:",
        "",
        *[f"- `{k}`: {v}" for k, v in VALUE_ERRORS.items()],
        "",
        "| Family | n | Coverage | Error verdicts right | Errors blocked | Correct blocked |",
        "|---|---|---|---|---|---|",
    ]
    for name, s in run["subsets"].items():
        lines.append(
            f"| {name} | {s['n']} | {_pct(s['coverage'])} | {_pct(s['precision_error_verdict'])} "
            f"| {_pct(s['blocked_error'])} | {_pct(s['blocked_correct'])} |"
        )
    lines.append(
        f"| **all** | {o['n']} | {_pct(o['coverage'])} | {_pct(o['precision_error_verdict'])} | {_pct(o['blocked_error'])} "
        f"| {_pct(o['blocked_correct'])} |"
    )
    lines += [
        "",
        f"Scored once with model `{run['model_version']}`. As with inequalities, **this is a specification test, not an",
        "accuracy estimate**: generator and verifier were written together and fixed on dev. The errors it misses are",
        "wrong steps inside lines that substitute into an expression (\"Substitute: 3(2) - 1 = 3\"), which the arithmetic",
        "check skips because, on real solutions, such lines are often trials that are then rejected. On real solutions",
        "the effect is measured by ProcessBench above: coverage of the dev split rose from 8.8% to 11.0% with no new",
        "false alarm.",
        "",
    ]
    return lines


def load_frozen(prefix: str, split: str) -> list[tuple[str, dict]]:
    """Frozen held-out runs of one generated set (`{prefix}_{split}_v*.json`), oldest release first."""
    paths = sorted(RESULTS.glob(f"{prefix}_{split}_v*.json"), key=_version_key)
    return [(p.stem.rsplit("_v", 1)[1], json.loads(p.read_text())) for p in paths]


TRIG_ERRORS = {
    "one_quadrant / wrong_quadrant": "one solution only, or the second one in the wrong quadrant (π + a for a sine, 180° - a for a cosine)",
    "special_angle / sign_slip": "π/3 for π/6 and back, the sign of the value lost while isolating the function",
    "extra_solution / half_interval": "a solution outside the interval, sin 2x solved only for x in [0, π)",
    "degrees_for_radians": "degrees written for a question in radians",
    "period_halved / period_doubled / one_family / particular_only": "general solutions: kπ for 2kπ, 2kπ for a tangent, "
    "one family missing, the solutions in one period given as the general solution",
    "final_transcription": "a correct derivation copied out wrongly",
    "invalid_step_correct_final": "a wrong step with a right final answer",
}
COND_ERRORS = {
    "one_inequality / union_instead": "a system answered with one inequality, or with the union",
    "sign_not_reversed / endpoint_swap": "dividing by a negative without reversing the sign, an endpoint included wrongly",
    "boundary_included / rounded_wrong_way": "the boundary of a strict inequality as the smallest integer, rounding the wrong way",
    "endpoints_counted / off_by_one / positives_only": "counting or adding the excluded endpoints, b - a for b - a + 1, "
    "the negative integers left out of a sum",
    "final_transcription": "a correct derivation copied out wrongly",
    "invalid_step_correct_final": "a wrong step with a right final answer",
}


MATRIX_ERRORS = {
    "entrywise / reversed_order / computed_anyway": "a product taken entry by entry, BA for AB, a product given for "
    "matrices whose sizes do not match",
    "ad_plus_bc / bc_minus_ad / no_signs": "2×2 determinants as ad + bc or bc - ad, 3×3 cofactor signs not alternated",
    "adjugate_only / no_negation / no_swap / minus_det / inverse_anyway": "the adjugate not divided by the determinant, "
    "the diagonal swapped without negating the rest (or the reverse), division by -det, an inverse of a singular matrix",
    "unchanged / reversed_rows / all_entries / entry_squares / sign_on_b / unscaled_b / diagonal / sign_flip": "a "
    "transpose left unchanged, the trace as the sum of all entries, A² as the square of each entry, a sign or a "
    "factor lost on B, the diagonal entries given as eigenvalues",
    "entry_slip / minor_slip / one_only": "a slip in one entry or minor, one eigenvalue of two",
    "wrong_statement": "right work with a wrong final statement",
    "false_sum / false_step / false_scale": "a wrong step with a right final answer",
}
IDENTITY_ERRORS = {
    "power_of_sum": "(a + b)^n written a^n + b^n, (sin u + cos u)² as sin² u + cos² u",
    "sign_slip": "a sign lost while expanding or factoring",
    "cancel_terms": "terms cancelled across a sum (x²/x - 9/3)",
    "double_angle / wrong_identity": "sin 2u as 2 sin u, a Pythagorean identity misremembered",
    "*_fudged": "the slip, then a jump to the side to be proved (a wrong step, right conclusion)",
    "*_false_claim": "the slip followed through to the claim that the statement is not an identity",
    "wrong_conclusion": "a correct chain with the conclusion that the statement is false",
}


SCHOOL_ERRORS = {
    "term_lost / term_extra / start_outside": "one multiple too few or too many, the first one outside the range",
    "half_forgotten / count_for_sum / last_for_sum": "n(a + l) without the half, a count or the last term given for a sum",
    "n_for_n_minus_1 / added_for_multiplied": "a + nd for the nth term, a geometric sequence continued by adding",
    "read_backwards / remainder_slip / zero_dropped": "remainders read top to bottom, one wrong remainder, a zero left out",
    "sign_ignored / swapped / double_value": "the sign of the quadrant ignored, sin and cos exchanged, 2 tan A for tan 2A",
    "signs / wrong_pair / stopped_early": "signs of the factors, a pair with the right product and the wrong sum, not fully factored",
    "sum_of_squares / conjugate_missing / root_left": "b² + c²d below, the conjugate missing above, a root left below",
    "repeats_ignored / all_letters / distinct_only": "repeated letters counted as different, all letters used, repeats never used",
    "final_transcription": "a correct derivation copied out wrongly",
}


def _generated_section(title: str, intro: list[str], where: str, errors: dict, runs: list[tuple[str, dict]], note: list[str]) -> list[str]:
    if not runs:
        return []
    run = runs[-1][1]
    o = run["overall"]
    lines = [
        f"## {title}",
        "",
        f"Added in v{runs[0][0]}. " + intro[0],
        *intro[1:],
        "",
        f"**Evaluation set.** `{where}` ({o['n']} test answers from {o['n_problems']} problems; dev is separate and",
        "disjoint by question), with errors that model known misconceptions:",
        "",
        *[f"- `{k}`: {v}" for k, v in errors.items()],
        "",
        "| Family | n | Coverage | Error verdicts right | Errors blocked | Correct blocked |",
        "|---|---|---|---|---|---|",
    ]
    for name, s in run["subsets"].items():
        lines.append(
            f"| {name} | {s['n']} | {_pct(s['coverage'])} | {_pct(s['precision_error_verdict'])} "
            f"| {_pct(s['blocked_error'])} | {_pct(s['blocked_correct'])} |"
        )
    lines.append(
        f"| **all** | {o['n']} | {_pct(o['coverage'])} | {_pct(o['precision_error_verdict'])} | {_pct(o['blocked_error'])} "
        f"| {_pct(o['blocked_correct'])} |"
    )
    return [*lines, "", f"Scored once with model `{run['model_version']}`. " + note[0], *note[1:], ""]


def trig_section(runs: list[tuple[str, dict]]) -> list[str]:
    return _generated_section(
        "Trigonometric equations",
        [
            "Equations in sin, cos and tan (linear, double angle, quadratic in one function) are solved",
            "with SymPy as periodic sets: every solution is a residue modulo a common period, so \"π/6 + 2kπ or 5π/6 + 2kπ\",",
            "\"(-1)^k π/6 + kπ\" and a list of angles on an interval are compared as sets, and a family whose period is",
            "too short or too long is named. Degrees are read from °, the word \"degrees\" or bounds such as 360; an",
            "answer in degrees to a question in radians is caught. When the question gives no interval and does not",
            "ask for the general solution, a correct but partial list is left unverified.",
        ],
        "data/trig/",
        TRIG_ERRORS,
        runs,
        ["As with the other generated sets, **this is a specification test, not an accuracy estimate**:",
         "generator and verifier were written together and fixed on dev."],
    )


def cond_section(runs: list[tuple[str, dict]]) -> list[str]:
    return _generated_section(
        "Systems of inequalities and integer conditions",
        [
            "A system (\"x + 1 > 3 and 2x - 5 ≤ 7\") is solved as the intersection, and a step may",
            "solve one of its inequalities or several together. An integer condition (\"the smallest integer x such",
            "that ...\", \"how many positive integers ...\", \"the sum of the integers ...\") is answered from the integer",
            "points of the solution set, and a step that keeps those integers (\"x > 5, so x ≥ 6\") is valid.",
        ],
        "data/conditions/",
        COND_ERRORS,
        runs,
        ["**A specification test, not an accuracy estimate** (generator and verifier written together, fixed on dev)."],
    )


def matrix_section(runs: list[tuple[str, dict]]) -> list[str]:
    return _generated_section(
        "Matrices",
        [
            "Matrices are read as `[[1, 2], [3, 4]]`, `[1 2; 3 4]` or a LaTeX `pmatrix`/`bmatrix`/`vmatrix`,",
            "and the goal (an expression in named matrices such as AB, 2A - B, A^T B or A^(-1), or the determinant,",
            "inverse, transpose, trace, rank or eigenvalues of one matrix) is computed exactly with SymPy. A product whose",
            "sizes do not match and the inverse of a singular matrix are answers in their own right. A wrong answer is",
            "compared with the results of known misconceptions, and the one that matches is named; steps that state a",
            "matrix are checked too.",
        ],
        "data/matrices/",
        MATRIX_ERRORS,
        runs,
        ["**A specification test, not an accuracy estimate** (generator and verifier written together, fixed on dev).",
         "No verdict on ProcessBench dev changed with this release."],
    )


def identity_section(runs: list[tuple[str, dict]]) -> list[str]:
    return _generated_section(
        "Proofs of identities",
        [
            "For \"prove / show / verify that L = R\" in up to three variables, every link of the written",
            "chain must itself be an identity (checked symbolically, with a numeric counterexample shown when it fails), and",
            "the valid links must join a form of L to a form of R. Restating the question does not count as a link. Known",
            "slips (a power or square root of a sum split term by term, sin 2u as 2 sin u, the reciprocal of a sum) are",
            "named. Concluding that a true identity is false, or proving a false one, is an incorrect answer.",
        ],
        "data/identities/",
        IDENTITY_ERRORS,
        runs,
        ["**A specification test, not an accuracy estimate** (generator and verifier written together, fixed on dev)."],
    )


def school_section(runs: list[tuple[str, dict]]) -> list[str]:
    return _generated_section(
        "School questions",
        [
            "The kinds of question the system could not read in the AI-labelled development answers:",
            "sums and counts of multiples, odd or even integers in a range; terms and sums of arithmetic and geometric",
            "sequences; conversion between number bases (digits are compared as a numeral, so 5623 in base 7 is not the",
            "number 5623); a trigonometric value from another one and the quadrant; words of k letters from a word with",
            "repeated letters. Two checks of form are new: a factored answer must be fully factored, and a rationalized one",
            "must have no root in its denominator. A range whose ends could count or not, with different answers, and a",
            "value that depends on a quadrant the question does not give are left unverified.",
        ],
        "data/school/",
        SCHOOL_ERRORS,
        runs,
        ["**A specification test, not an accuracy estimate** (generator and verifier written together, fixed on dev)."],
    )


STREAMING_SPLITS = [
    ("test", "HG-Bench test"),
    ("test_ood", "HG-Bench test-OOD"),
    ("pb_test", "ProcessBench test"),
    ("ineq_test", "Inequalities"),
    ("value_test", "Value problems"),
    ("trig_test", "Trigonometric equations"),
    ("cond_test", "Systems, integer conditions"),
    ("matrix_test", "Matrices"),
    ("identity_test", "Proofs of identities"),
    ("school_test", "School questions"),
]


def load_streaming() -> list[tuple[str, str, dict]]:
    """The latest frozen streaming run of each held-out split: (label, version, result)."""
    out = []
    for split, label in STREAMING_SPLITS:
        runs = load_frozen("streaming", split)
        if runs:
            out.append((label, runs[-1][0], runs[-1][1]))
    return out


def teacher_section(runs: list[tuple[str, dict]]) -> list[str]:
    """Real tutor answers labelled by teachers (docs/teacher_study.md); shown once a frozen test run exists."""
    if not runs:
        return []
    lines = [
        "## Real tutor answers labelled by teachers",
        "",
        "Answers from a deployed tutor model, each labelled blind by two or more teachers; gold by agreement or",
        "adjudication (protocol: [teacher_study.md](teacher_study.md)). The split grows as labels arrive, so each",
        "frozen run names the version of the split it scored; compare releases only on the same version.",
        "",
        "| Release | Split version | n | Wrong | Error verdicts that are right | Correct blocked | Wrong blocked "
        "| Decided | AUROC |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for version, res in runs:
        o = res["overall"]
        auroc = "n/a" if o.get("auroc") is None else f"{o['auroc']:.3f}"
        lines.append(f"| v{version} | `{res.get('data_sha256', '—')}` | {o['n']} | {_pct(o['error_rate'])} | "
                     f"{_pct(o['precision_error_verdict'])} | {_pct(o['blocked_correct'])} | {_pct(o['blocked_error'])} | "
                     f"{_pct(o['coverage'])} | {auroc} |")
    agreement = RESULTS / "teacher_agreement.json"
    if agreement.exists():
        ag = json.loads(agreement.read_text())["agreement"]
        alpha = ag["wrong_vs_right"]["alpha"]
        lines += ["", f"Teacher agreement (wrong vs right) at the last build: Krippendorff's alpha "
                      f"{'n/a' if alpha is None else f'{alpha:.3f}'} over {ag['items_with_2plus_labels']} answers with two "
                      f"or more labels, from {ag['annotators']} teachers."]
    return [*lines, ""]


def ai_labels_section(runs: list[tuple[str, dict]]) -> list[str]:
    """Tutor answers labelled by two AI models, a stand-in until teachers label them; frozen test runs."""
    if not runs:
        return []
    lines = [
        "## Tutor answers labelled by AI models (not by teachers)",
        "",
        "**No person has checked these labels.** Two Claude models (Opus 5.6 and Sonnet 5.6) each labelled the same",
        "answers without seeing the other's labels, the answer key or this system's verdict. The answers were",
        "written by Claude Haiku 5.5 told to reply in a hurry, to questions written by AI models",
        "([teacher_study.md](teacher_study.md)). The share of wrong answers comes from that prompt and says",
        "nothing about real tutors.",
        "",
        "| Release | Split version | n | Wrong | Wrong blocked | Correct blocked | Approved answers that are right | Decided | AUROC |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for version, res in runs:
        o = res["overall"]
        v = o["verdicts"]
        wrong = sum(c["error"] for c in v.values())
        ok = o["n"] - wrong
        ci = o["ci95"]["blocked_error"]
        approved = v["correct"]["error"] + v["correct"]["correct"]
        lines.append(
            f"| v{version} | `{res['data_sha256']}` | {o['n']} | {wrong} | {_pct(o['blocked_error'])} of {wrong} "
            f"[{100 * ci[0]:.1f}, {100 * ci[1]:.1f}] | {_pct(o['blocked_correct'])} of {ok} | "
            f"{v['correct']['correct']} of {approved} | {_pct(o['coverage'])} | {o['auroc']:.3f} |"
        )
    agreement = RESULTS / "ai_labels_agreement.json"
    if agreement.exists():
        ag = json.loads(agreement.read_text())["agreement"]
        lines += [
            "",
            f"The two models gave the same wrong-or-right label to {_pct(ag['wrong_vs_right']['agreement'])} of "
            f"{ag['items_with_2plus_labels']} answers and the same first wrong step in {_pct(ag['first_wrong_step']['exact'])} of "
            f"{ag['first_wrong_step']['pairs']} wrong ones. That is not evidence that the labels are right: models from one",
            "family can share a blind spot, and the agreement of people is still unmeasured.",
        ]
    return [*lines, ""]


def _judge_ci(res: dict, system: str, key: str) -> str:
    ci = ((res.get("ci95") or {}).get(system) or {}).get(key)
    return f" [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]" if ci else ""


def word_section(runs: list[tuple[str, dict]]) -> list[str]:
    """Word problems translated by an LLM (roadmap phase 13), frozen test runs."""
    if not runs:
        return []
    lines = [
        "## Word problems translated by a language model",
        "",
        "Optional and off by default (`HG_FORMALIZER_MODEL`). A language model translates the *question* into a small",
        "program; it never sees the answer and never judges it. The system runs the program itself and compares the",
        "result with the answer's final value. A translation is used only if it invents no number and every one of",
        "several independent translations agrees. The set is ProcessBench's GSM8K part; the agreement rule and the",
        "reading of number words were fixed on dev.",
        "",
        "| Release | Model | n | | Decided | Wrong blocked | Correct blocked | `correct` verdicts that are right |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for version, res in runs:
        o = res["overall"]
        for when, name in (("before", "verifiers alone"), ("after", "with translation")):
            m = o[when]
            right = "—" if m["correct_precision"] is None else f"{_pct(m['correct_precision'])} of {m['n_correct_verdicts']}"
            lines.append(f"| v{version} | {res['model'].split('.f')[0]} | {o['n']} | {name} | {_pct(m['coverage'])} | "
                         f"{_pct(m['blocked_error'])} | {_pct(m['blocked_correct'])} | {right} |")
    o = runs[-1][1]["overall"]
    status = ", ".join(f"{n} {s}" for s, n in o["translation_status"].items())
    return [*lines, "", f"Translations in the latest run, by answer ({runs[-1][1]['samples']} per question, {runs[-1][1]['min_agree']} must agree): "
                        f"{status}. GSM8K is public, so the model may have seen these problems in training; new problems can be harder to translate.", ""]


JUDGE_SYSTEMS = [("verifiers", "Verifiers alone"), ("judge", "LLM judge alone"), ("hybrid", "Hybrid: verifiers, then judge"),
                 ("judge_strict", "Judge, strict threshold"), ("hybrid_strict", "Hybrid, strict threshold")]


def judge_section(runs: list[tuple[str, dict]]) -> list[str]:
    """An LLM judge and the hybrid (roadmap phase 14), the latest frozen test run."""
    if not runs:
        return []
    version, res = runs[-1]
    lines = [
        "## A language model as the judge, and a hybrid",
        "",
        f"`{res['model']}` ({res['effort']} effort) reads the question and the numbered steps and names the first wrong step.",
        "The hybrid keeps the verifiers' verdict where they reach one and uses the judge elsewhere. The strict variants act",
        "only on a judge probability at or above a threshold chosen on dev to block at most 3% of correct solutions.",
        f"ProcessBench test, v{version}, {res['n']} of {res['n_split']} solutions, scored once; 95% intervals over problems.",
        "",
        "| System | Decided | Wrong blocked | Correct blocked | Error verdicts that are right | First wrong step exact | ProcessBench F1 |",
        "|---|---|---|---|---|---|---|",
    ]
    for key, name in JUDGE_SYSTEMS:
        m = res["overall"][key]
        lines.append(f"| {name} | {_pct(m['coverage'])} | {_pct(m['blocked_error'])}{_judge_ci(res, key, 'blocked_error')} | "
                     f"{_pct(m['blocked_correct'])}{_judge_ci(res, key, 'blocked_correct')} | {_pct(m['precision_error'])}{_judge_ci(res, key, 'precision_error')} | "
                     f"{_pct(m['step_exact_when_caught'])} | {m['processbench_f1']:.3f} |")
    d = (res.get("ci95") or {}).get("hybrid_minus_judge")
    if d:
        lines += ["", "Hybrid minus judge, paired on the same problems, 95% interval in percentage points: wrong blocked "
                      f"[{100 * d['blocked_error'][0]:+.1f}, {100 * d['blocked_error'][1]:+.1f}], correct blocked "
                      f"[{100 * d['blocked_correct'][0]:+.1f}, {100 * d['blocked_correct'][1]:+.1f}]."]
    return [*lines, "", "ProcessBench and its labels have been public since December 2024, so a recent model may have seen them;",
            "the next table repeats the test on problems it cannot have seen. A judge's verdict is an opinion, without the proof a verifier's verdict carries,",
            "and it costs a paid request for every answer.", ""]


GENERATED_LABELS = {"ineq": "Inequalities", "value": "Value problems", "trig": "Trigonometric equations",
                    "cond": "Systems, integer conditions", "matrix": "Matrices", "identity": "Proofs of identities"}


def judge_unseen_section(runs: list[tuple[str, dict]]) -> list[str]:
    """The judge on this project's generated sets, which it cannot have seen in training."""
    if not runs:
        return []
    version, res = runs[-1]
    lines = [
        "### The judge on problems it cannot have seen",
        "",
        f"The same model, prompt and strict threshold on {res['n']} answers drawn at random from the held-out generated sets",
        f"(equal numbers per set; v{version}, scored once). These were written in December 2026, after the model was trained.",
        "**The verifiers' own figures here are a specification test**: they were written together with these sets. The figures",
        "to read are the judge's. The mistakes are injected by the generator, so they may differ from a real tutor's.",
        "",
        "| System | Decided | Wrong blocked | Correct blocked | Error verdicts that are right |",
        "|---|---|---|---|---|",
    ]
    for key, name in JUDGE_SYSTEMS:
        m = res["overall"][key]
        lines.append(f"| {name} | {_pct(m['coverage'])} | {_pct(m['blocked_error'])}{_judge_ci(res, key, 'blocked_error')} | "
                     f"{_pct(m['blocked_correct'])}{_judge_ci(res, key, 'blocked_correct')} | "
                     f"{_pct(m['precision_error'])}{_judge_ci(res, key, 'precision_error')} |")
    lines += ["", "| Set | Judge: wrong blocked | Judge: correct blocked | Strict: wrong blocked | Strict: correct blocked |",
              "|---|---|---|---|---|"]
    for key, name in GENERATED_LABELS.items():
        j, s = res["subsets"][key]["judge"], res["subsets"][key]["judge_strict"]
        lines.append(f"| {name} | {_pct(j['blocked_error'])} | {_pct(j['blocked_correct'])} | {_pct(s['blocked_error'])} | "
                     f"{_pct(s['blocked_correct'])} |")
    return [*lines, ""]


def streaming_section(runs: list[tuple[str, str, dict]]) -> list[str]:
    if not runs:
        return []
    first = min((v for _, v, _ in runs), key=lambda v: tuple(map(int, v.split("."))))
    lines = [
        "## Streaming verification",
        "",
        f"Added in v{first}. A tutor model writes its answer token by token. `POST /v1/score/partial` and the",
        "`/v1/stream` WebSocket check every step as soon as it is complete (a line break, sentence end, arrow or",
        "semicolon follows it and no bracket or `$` is open) and run only the step checks, because the last step",
        "written so far is not the answer. An alert is *confirmed* once a later step is complete; in a paragraph",
        "that substitutes or checks values, only once that paragraph has closed, because a false equation there is",
        "often written down to be rejected (\"2 + 1 = 1 (False)\"). A confirmed alert recommends stopping the",
        "generation. The finished answer is scored as before, so no verdict changes.",
        "",
        "Each held-out answer was replayed one complete step at a time (`experiments/streaming_eval.py`). *Caught",
        "early*: wrong answers with a confirmed alert before they are finished; *caught at the end*: wrong answers",
        "whose finished verdict is `incorrect` or `flawed_reasoning`; *written*: median share of the answer written",
        "when the alert fired; *false alerts*: correct answers with a confirmed alert; *agree*: confirmed alerts",
        "whose finished answer is also judged wrong. The last two columns use provisional (unconfirmed) alerts.",
        "",
        "| Held-out split | n | Caught at the end | Caught early | Written | False alerts | Agree "
        "| Caught early (provisional) | False alerts (provisional) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for label, _, run in runs:
        o = run["overall"]
        lines.append(
            f"| {label} | {o['n']} | {_pct(o['final_catch'])} | {_pct(o['early_catch'])} | "
            f"{_pct(o['seen_at_alert']) if o['seen_at_alert'] is not None else '—'} | {_pct(o['false_alert'])} | "
            f"{_pct(o['alert_agrees']) if o['alert_agrees'] is not None else '—'} | {_pct(o['early_catch_any'])} | "
            f"{_pct(o['false_alert_any'])} |"
        )
    lines += [
        "",
        "Errors in the final statement only (a right derivation copied out wrongly, a wrong last line) can be",
        "caught only at the end, which is why early catches are lower than final ones. On dev, confirmation",
        "removed the one false alert that provisional alerts raised on ProcessBench (a value substituted to be",
        "rejected), at the cost of catching some generated errors later. On ProcessBench test, 20 of 841",
        "correct solutions (2.4%) got a confirmed alert; every one of them is also blocked when finished (the",
        "finished verdict blocks 3.0% of correct solutions), so streaming adds no false alarm of its own, it",
        "raises the existing ones earlier. Three ProcessBench test answers timed out in the replay (60 s each) and",
        "count as not caught, which is why its *caught at the end* is 167 of 1,598 here and 168 in the table above.",
        "",
    ]
    return lines


def render(
    frozen: dict,
    current: dict,
    train_m: dict,
    processbench: list[tuple[str, dict]] | None = None,
    inequality: list[tuple[str, dict]] | None = None,
    value: list[tuple[str, dict]] | None = None,
    trig: list[tuple[str, dict]] | None = None,
    cond: list[tuple[str, dict]] | None = None,
    matrix: list[tuple[str, dict]] | None = None,
    identity: list[tuple[str, dict]] | None = None,
    streaming: list[tuple[str, str, dict]] | None = None,
    teacher: list[tuple[str, dict]] | None = None,
    word: list[tuple[str, dict]] | None = None,
    judge: list[tuple[str, dict]] | None = None,
    judge_unseen: list[tuple[str, dict]] | None = None,
    ai_labels: list[tuple[str, dict]] | None = None,
    school: list[tuple[str, dict]] | None = None,
) -> str:
    fz, cur = frozen["splits"], current["splits"]
    cov = {s: fz[s]["verifier"] for s in fz}
    lat = current.get("api_latency") or frozen.get("api_latency") or {}
    changed = [
        s
        for s in fz
        if any(
            abs(fz[s]["systems"]["hybrid"]["point"][k] - cur[s]["systems"]["hybrid"]["point"][k]) > 1e-9
            for k in ("auroc", "catch_block", "false_block")
        )
    ]
    lines = [
        "# Results",
        "",
        "<!-- Generated by `python -m experiments.report`. Do not edit by hand. -->",
        "",
        f"Headline and per-split numbers are the **frozen first evaluation** of model `{frozen['model_version']}`",
        f"(`experiments/results/metrics_frozen_v1.0.0.json`). The currently shipped model is `{current['model_version']}`;",
        "its numbers are under \"Held-out failures and post-hoc fixes\". Everything is produced by `make evaluate report`. Intervals are 95% cluster-bootstrap CIs",
        "(1,000 resamples of whole *problems*, because each problem contributes several answers).",
        "",
        "**Thresholds.** \"Blocked\" means risk ≥ the student-level *block* threshold (0.60-0.75) and \"flagged\"",
        "means risk ≥ the *warn* threshold (0.30-0.45), as deployed. Every system is scored with the same policy.",
        "",
        "## Headline",
        "",
    ]
    t, o, c = (fz[s]["systems"] for s in ("test", "test_ood", "challenge"))
    lines += [
        f"- **v0.2 detects nothing on unseen problems.** It reported AUROC 1.000 on its own (leaky) split, but scores "
        f"AUROC {t['legacy_v02']['point']['auroc']:.2f} on Test and {o['legacy_v02']['point']['auroc']:.2f} on Test-OOD, which is chance. "
        f"It blocks {_pct(o['legacy_v02']['point']['catch_block'])} of hallucinations and {_pct(o['legacy_v02']['point']['false_block'])} of correct answers on Test-OOD.",
        f"- **v1 blocks {_pct(t['hybrid']['point']['catch_block'])} / {_pct(o['hybrid']['point']['catch_block'])} of hallucinated answers "
        f"(Test / Test-OOD) while blocking {_pct(t['hybrid']['point']['false_block'])} / {_pct(o['hybrid']['point']['false_block'])} of correct ones.** "
        f"Symbolic verification decides {_pct(cov['test']['coverage'])} / {_pct(cov['test_ood']['coverage'])} of answers.",
        f"- **On hand-written tutor answers (Challenge)**, v1 blocks {_pct(c['hybrid']['point']['catch_block'])} of hallucinations "
        f"and {_pct(c['hybrid']['point']['false_block'])} of correct answers. The verifiers cover {_pct(cov['challenge']['coverage'])}: word problems, "
        "inequalities (verified since v1.2.0), geometry and number theory were out of scope, and those answers are scored ≈0.5 and sent to "
        f"teacher review ({_pct(c['hybrid']['point']['false_flag'])} of correct answers flagged, none blocked).",
        f"- **Surface text carries no signal.** The text-only classifier scores AUROC {t['text_only']['point']['auroc']:.2f} / {o['text_only']['point']['auroc']:.2f} / "
        f"{c['text_only']['point']['auroc']:.2f}. In HG-Bench, hedges and confident phrasing are sampled independently of correctness, so a",
        "  detector cannot win by keying on tone. Checking the mathematics is the only route.",
        f"- **Step checking matters.** With only the final-answer check, Test-OOD recall drops from {_pct(o['hybrid']['point']['catch_block'])} to "
        f"{_pct(o['final_answer_only']['point']['catch_block'])}: answers with a correct result but an invalid step are invisible without it.",
        f"- **Calibration.** Expected calibration error of the deployed risk is {t['hybrid']['point']['ece']:.3f} / {o['hybrid']['point']['ece']:.3f} / {c['hybrid']['point']['ece']:.3f}, "
        f"against {t['legacy_v02']['point']['ece']:.3f} / {o['legacy_v02']['point']['ece']:.3f} / {c['legacy_v02']['point']['ece']:.3f} for v0.2.",
    ]
    if lat:
        lines.append(
            f"- **Latency.** End-to-end `POST /v1/score`: p50 {lat['p50_ms']:.0f} ms, p95 {lat['p95_ms']:.0f} ms, p99 {lat['p99_ms']:.0f} ms "
            f"({lat['machine']}; {lat['note']})."
        )
    lines += ["", "![Blocked answers per system](assets/results-blocked.png)", ""]

    for split in ("test", "test_ood", "challenge"):
        sm = fz[split]
        lines += [
            f"## {SPLIT_LABELS[split]}",
            "",
            f"n = {sm['n']} answers ({sm['n_hallucinated']} hallucinated) from {sm['n_clusters']} problems. "
            f"Verifier coverage {_pct(sm['verifier']['coverage'])}; when the verifiers decide, their verdict matches the label "
            f"{_pct(sm['verifier']['verdict_accuracy_when_decided'])} of the time.",
            "",
            table(sm),
            "",
        ]
    lines += [
        "## Calibration",
        "",
        "![Reliability diagram](assets/results-reliability.png)",
        "",
        "The deployed risk is calibrated on `dev` with isotonic regression, then clipped to the verifier's evidence",
        "bounds (see `backend/app/core/scoring.py`). Verified answers land near 0.01 or 0.99. Unverifiable answers land near",
        "0.5, which is the honest probability when there is no evidence: they go to review and are never blocked.",
        "",
        "## Where errors are caught (Test-OOD)",
        "",
        "![Blocked by error type](assets/results-error-types.png)",
        "",
        breakdown_table(fz["test_ood"], "error_type"),
        "",
        breakdown_table(fz["test_ood"], "family"),
        "",
        breakdown_table(fz["test_ood"], "style"),
        "",
        "## Model selection (dev)",
        "",
        "Candidates trained on `train` with verifier dropout (every row duplicated with its evidence masked) and scored on",
        "`dev` and on a masked copy of `dev`. The masked column measures what each candidate can do when the verifiers",
        "cannot decide.",
        "",
        "| Candidate | dev AUROC | dev Brier | masked-dev AUROC |",
        "|---|---|---|---|",
    ]
    for name, mm in train_m["candidates"].items():
        lines.append(f"| {name.replace('_', ' ')} | {mm['dev']['auroc']:.4f} | {mm['dev']['brier']:.4f} | {mm['dev_masked']['auroc']:.4f} |")
    lines += [
        "",
        "Logistic regression is exported: it matches the tree models when evidence is available, it is exactly portable",
        "to a small JSON file (no pickles), and every prediction decomposes into per-feature contributions that the API",
        "returns. The tree models gain about 0.05 masked AUROC, which is close to chance anyway.",
        "",
        "## Held-out failures and post-hoc fixes",
        "",
        "The numbers above are the **frozen** first evaluation of the held-out splits. That run had three errors:",
        "",
        "1. `What is -6(-4 - (-9)) + 6?` → `84. I'm fairly confident in this.` (wrong; unverified). The step splitter",
        "   read `84.` as a numbered-list marker and dropped the answer.",
        "2. `Find the definite integral of 1 from x = -2 to x = 1.` → `3. This is definitely correct.` (correct; unverified,",
        "   so flagged for review). Same cause.",
        "3. A chatty, markdown answer to `f'(x)` for `x sin(x) + x` stated `d/dx[x] = x` but had the right final answer",
        "   (missed). The step checker skipped sides that are a bare letter, a rule meant for labels such as `y = ...`.",
        "",
        "Both causes were fixed after the freeze: a numbered-list marker now needs at least two numbered lines, and",
        "bare-letter sides are checked inside derivative and integral operator chains. Writing the unit tests surfaced four",
        "more issues, also fixed: a side condition (`for x ≠ 2`) was read as the claim; with several relations in one",
        "sentence the first was used; a step that recovered from an earlier error was flagged too; a rounded step",
        "(`x ≈ 0.333`) was treated as exact. Regression tests cover all six. Separately, the risk of `unverified` answers",
        "is now held in [0.50, 0.59] (it was ≈0.49 in the frozen run): always above the review threshold and below every",
        "block threshold, so unverified answers always reach review and are never blocked.",
    ]
    if changed:
        lines.append("Post-fix results, which are *no longer a clean held-out estimate* because the fixes were made after seeing these errors:")
        lines.append("")
        lines.append("| Split | AUROC | Blocked: hallucinated | Blocked: correct | Coverage |")
        lines.append("|---|---|---|---|---|")
        for s in ("test", "test_ood", "challenge"):
            p = cur[s]["systems"]["hybrid"]["point"]
            lines.append(f"| {s} | {p['auroc']:.3f} | {_pct(p['catch_block'])} | {_pct(p['false_block'])} | {_pct(cur[s]['verifier']['coverage'])} |")
    lines += ["", *processbench_section(processbench or [])]
    lines += inequality_section(inequality or [])
    lines += value_section(value or [])
    lines += trig_section(trig or [])
    lines += cond_section(cond or [])
    lines += matrix_section(matrix or [])
    lines += identity_section(identity or [])
    lines += school_section(school or [])
    lines += word_section(word or [])
    lines += judge_section(judge or [])
    lines += judge_unseen_section(judge_unseen or [])
    lines += streaming_section(streaming or [])
    lines += teacher_section(teacher or [])
    lines += ai_labels_section(ai_labels or [])
    lines += [
        "",
        "## Threats to validity",
        "",
        "- **HG-Bench is synthetic.** Its errors are misconception-based and propagate through the solution, and it has",
        "  six surface styles, but it is generated by the same team that wrote the verifiers. Perfect in-scope recall",
        "  means the verifiers handle these families and notations. It does not mean they handle every tutor answer.",
        "- **The challenge set is small (72 items) and was written by the developers** after the verifiers existed. Its first",
        "  run was used for error analysis (five extraction bugs were fixed; the pre-fix run is kept in",
        "  `experiments/results/challenge_first_pass.jsonl`). Treat it as an honest smoke test, not a benchmark.",
        "- **Scope.** Linear and quadratic equations, 2×2 linear systems, arithmetic, polynomial expansion, derivatives,",
        "  integrals (indefinite and definite), limits, one-variable inequalities and their systems, trigonometric",
        "  equations, value problems (number theory, goals over solutions, function values, extreme values, plain",
        "  counting, integer conditions, ranges, sequences, number bases), matrices and proofs of identities.",
        "  Everything else is *unverified*: it",
        "  is routed to a human, never auto-approved, but it is also not detected. On real solutions (ProcessBench)",
        "  that is still about nine answers in ten.",
        "- **Real solutions.** ProcessBench (above) is real LLM output, but competition math rather than tutoring. A",
        "  deployment still needs answers from its own tutor model, labelled by teachers. The feedback endpoint and",
        "  `experiments/retrain_from_feedback.py` exist so this data can be collected.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    frozen = json.loads((RESULTS / "metrics_frozen_v1.0.0.json").read_text())
    current = json.loads((RESULTS / "metrics.json").read_text())
    train_m = json.loads((RESULTS / "train_results.json").read_text())
    ASSETS.mkdir(parents=True, exist_ok=True)
    fig_rates(frozen, ASSETS / "results-blocked.png")
    fig_reliability(RESULTS / "predictions_frozen", ASSETS / "results-reliability.png")
    fig_error_types(frozen, ASSETS / "results-error-types.png")
    (DOCS / "results.md").write_text(
        render(
            frozen, current, train_m, load_processbench(), load_inequality(), load_value(),
            load_frozen("trig", "trig_test"), load_frozen("conditions", "cond_test"),
            load_frozen("matrix", "matrix_test"), load_frozen("identity", "identity_test"), load_streaming(),
            load_frozen("teacher", "teacher_test"), load_frozen("formalize", "pb_test"), load_frozen("judge", "pb_test"),
            load_frozen("judge", "gen_test"), ai_labels=load_frozen("ai_labels", "ai_test"),
            school=load_frozen("school", "school_test"),
        ),
        encoding="utf-8",
    )
    print("docs/results.md and docs/assets/results-*.png written")


if __name__ == "__main__":
    main()
