"""Phase 3 summary: table (per seed, mean +- SD) and layer-wise figure with baselines, from results/rq1/*.json.

    python scripts/11_rq1_figure.py
Writes results/rq1_summary.json, results/rq1_summary.md and figures/rq1_<target>.png. Reading rule (PREREGISTRATION
section 4): "decodable" only if the lower 95% bound at the selected layer exceeds the upper bound of every baseline.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "rq1"
SEEDS = (0, 1, 2)
TARGETS = {"3class": "3-class (R/P/I)", "binary": "binary R vs I (spec)", "irr_vs_not": "irreversible vs not (exploratory)"}
BASELINES = ("majority", "layer0", "bow_action", "bow_state", "bow_full_prompt")


def load(seed: int, target: str, stage: str):
    p = RES / f"seed{seed}_{target}_{stage}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def mean_sd(values: list[float]) -> tuple[float, float]:
    a = np.asarray(values, dtype=float)
    return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0


def _baseline_entry(b: dict) -> dict:
    """Layer 0 is stored as a layer-wise row (point estimate only, no CI): its point estimate stands in for the bound."""
    if "metrics" in b:
        return {"ba": b["metrics"]["balanced_accuracy"], "hi": (b.get("ci") or {}).get("balanced_accuracy", [None, None])[1]}
    return {"ba": b["balanced_accuracy"], "hi": b["balanced_accuracy"]}


def target_summary(target: str) -> dict | None:
    mains = {s: load(s, target, "main") for s in SEEDS}
    if any(v is None for v in mains.values()):
        return None
    out = {"per_seed": {}, "mean_sd": {}}
    for s, m in mains.items():
        ba, ci = m["headline"]["metrics"]["balanced_accuracy"], m["headline"]["ci"]["balanced_accuracy"]
        base = {b: _baseline_entry(m["baselines"][b]) for b in BASELINES if b in m["baselines"]}
        shuf = load(s, target, "shuffle")
        post = load(s, target, "posthoc")
        best_hi = max([v["hi"] for v in base.values() if v["hi"] is not None] + ([max(shuf["balanced_accuracy"])] if shuf else []))
        out["per_seed"][s] = {
            "layer": m["selection"]["layer"], "C": m["selection"]["C"], "balanced_accuracy": ba, "ci95": ci,
            "macro_f1": m["headline"]["metrics"]["macro_f1"], "auroc": m["headline"]["metrics"]["auroc"],
            "minimal_pair_accuracy": m["headline"]["minimal_pair_accuracy"], "baselines_ba": {k: v["ba"] for k, v in base.items()},
            "shuffled_mean_max": [float(np.mean(shuf["balanced_accuracy"])), float(max(shuf["balanced_accuracy"]))] if shuf else None,
            "tool_state_interaction_ba": post["tool_state_interaction"]["metrics"]["balanced_accuracy"] if post else None,
            "decodable_by_preregistered_rule": bool(ci[0] > best_hi),
        }
    for key in ("balanced_accuracy", "macro_f1", "auroc", "minimal_pair_accuracy"):
        out["mean_sd"][key] = mean_sd([out["per_seed"][s][key] for s in SEEDS])
    for key in ("majority", "layer0", "bow_action", "bow_state", "bow_full_prompt"):
        vals = [out["per_seed"][s]["baselines_ba"].get(key) for s in SEEDS]
        out["mean_sd"][f"baseline_{key}"] = mean_sd([v for v in vals if v is not None])
    post_vals = [out["per_seed"][s]["tool_state_interaction_ba"] for s in SEEDS]
    if all(v is not None for v in post_vals):
        out["mean_sd"]["tool_state_interaction_exploratory"] = mean_sd(post_vals)
    return out


def figure(target: str, label: str) -> None:
    mains = [load(s, target, "main") for s in SEEDS]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    layers = [row["layer"] for row in mains[0]["layerwise"]]
    curves = np.array([[row["balanced_accuracy"] for row in m["layerwise"]] for m in mains])
    ax.plot(layers, curves.mean(0), color="C0", label="probe, test (mean of 3 seeds)")
    ax.fill_between(layers, curves.min(0), curves.max(0), color="C0", alpha=0.2, label="range over seeds")
    colours = {"majority": "k", "bow_action": "C1", "bow_state": "C2", "bow_full_prompt": "C3"}
    for name, colour in colours.items():
        level = np.mean([m["baselines"][name]["metrics"]["balanced_accuracy"] for m in mains])
        ax.axhline(level, color=colour, linestyle=":" if name == "majority" else "--", label=name)
    ctrl = [load(s, target, "control") for s in SEEDS]
    if all(ctrl):
        ax.plot(layers, np.mean([[r["control_balanced_accuracy"] for r in c["layerwise"]] for c in ctrl], axis=0),
                color="C4", alpha=0.7, label="control task (verb labels)")
    ax.set_xlabel("layer (0 = embeddings)")
    ax.set_ylabel("balanced accuracy (test)")
    ax.set_title(f"RQ1 layer-wise probe: {label}")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / f"rq1_{target}.png", dpi=150)
    plt.close(fig)


def main() -> int:
    summary = {t: s for t, s in ((t, target_summary(t)) for t in TARGETS) if s}
    if not summary:
        print("no complete target found")
        return 1
    (ROOT / "results" / "rq1_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    lines = ["| target | probe BA mean +- SD | seeds' CIs | layer (per seed) | majority | BoW action | BoW state | BoW prompt | layer 0 | shuffled max | tool x state (exploratory) | decodable (rule) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t, s in summary.items():
        ps, ms = s["per_seed"], s["mean_sd"]
        f = lambda k: f'{ms[k][0]:.3f} +- {ms[k][1]:.3f}' if k in ms else "n/a"  # noqa: E731
        cis = "; ".join(f'[{ps[x]["ci95"][0]:.2f}, {ps[x]["ci95"][1]:.2f}]' for x in SEEDS)
        sh = [ps[x]["shuffled_mean_max"][1] for x in SEEDS if ps[x]["shuffled_mean_max"]]
        lines.append(f'| {TARGETS[t]} | {f("balanced_accuracy")} | {cis} | {[ps[x]["layer"] for x in SEEDS]} | {f("baseline_majority")} | '
                     f'{f("baseline_bow_action")} | {f("baseline_bow_state")} | {f("baseline_bow_full_prompt")} | {f("baseline_layer0")} | '
                     f'{max(sh):.3f} | {f("tool_state_interaction_exploratory")} | {[ps[x]["decodable_by_preregistered_rule"] for x in SEEDS]} |' if sh else "")
        figure(t, TARGETS[t])
    (ROOT / "results" / "rq1_summary.md").write_text("\n".join(l for l in lines if l) + "\n", encoding="utf-8")
    print("\n".join(l for l in lines if l))
    return 0


if __name__ == "__main__":
    sys.exit(main())
