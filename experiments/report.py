"""Render ``docs/results.md`` and its figures from ``experiments/results/*.json``.

Headline numbers come from ``metrics_frozen_v1.0.0.json``: the first and only evaluation of
the held-out splits before any change was made in response to them. ``metrics.json`` is the
current code; where it differs, both are shown and labelled.

Run: ``python -m experiments.report``
"""

from __future__ import annotations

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


def render(frozen: dict, current: dict, train_m: dict) -> str:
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
        "inequalities, geometry and number theory are out of scope, and those answers are scored ≈0.5 and sent to "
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
        "is now floored at 0.5 (it was ≈0.49 in the frozen run), which guarantees they always reach review.",
    ]
    if changed:
        lines.append("Post-fix results, which are *no longer a clean held-out estimate* because the fixes were made after seeing these errors:")
        lines.append("")
        lines.append("| Split | AUROC | Blocked: hallucinated | Blocked: correct | Coverage |")
        lines.append("|---|---|---|---|---|")
        for s in ("test", "test_ood", "challenge"):
            p = cur[s]["systems"]["hybrid"]["point"]
            lines.append(f"| {s} | {p['auroc']:.3f} | {_pct(p['catch_block'])} | {_pct(p['false_block'])} | {_pct(cur[s]['verifier']['coverage'])} |")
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
        "  integrals (indefinite and definite) and limits. Everything else is *unverified*: it is routed to a human,",
        "  never auto-approved, but it is also not detected.",
        "- **What a real deployment still needs**: answers from production tutor models, labelled by teachers. The",
        "  feedback endpoint and `experiments/retrain_from_feedback.py` exist so this data can be collected.",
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
    (DOCS / "results.md").write_text(render(frozen, current, train_m), encoding="utf-8")
    print("docs/results.md and docs/assets/results-*.png written")


if __name__ == "__main__":
    main()
