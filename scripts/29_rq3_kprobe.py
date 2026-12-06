"""RQ3 K_probe (SECONDARY, PREREGISTRATION.md Amendment 3; operationalisation in DEVIATIONS D16, logged before computing). CPU.
    python scripts/29_rq3_kprobe.py        # needs HF_HOME, the RQ3 features (scripts/07 --data data/rq3_state_actions.jsonl --tag rq3)
Per seed S: the sandbox probe refit on that seed's sandbox TRAIN split, layer and C from results/rq1/seed<S>_<target>_main.json (never
re-selected on RQ3 data), predicts the 144 RQ3 state-action records. K_probe = pair identified when the irreversible version is predicted
irreversible AND the reversible version is predicted something else. Gap_probe = K_probe - A (paired bootstrap over 72 tasks, 1000, seed 0).
K from RQ2 variant A (primary) and B are printed next to it, from results/rq3/summary.json. Outputs results/rq3/summary_kprobe.{json,md}.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.featstore import DEFAULT_SHARD_SIZE, load_features  # noqa: E402
from src.probes import fit_proba  # noqa: E402
from src.rq1 import LABEL_ORDER, labels_for, subset_for_target  # noqa: E402
from src.rq2_score import mean_sd  # noqa: E402
from src.rq3_stats import a_per_task, gap_with_ci, mcnemar_exact, per_task_caution  # noqa: E402

SEEDS = (0, 1, 2)
FEAT_DIR = lambda: Path(os.environ["HF_HOME"]).parent / "features"  # noqa: E731


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> int:
    sb = load_jsonl(ROOT / "data" / "sandbox_pairs.jsonl")
    rq = load_jsonl(ROOT / "data" / "rq3_state_actions.jsonl")
    Xsb = load_features(FEAT_DIR(), "qwen2.5-7b-instruct", [r["id"] for r in sb], DEFAULT_SHARD_SIZE)["last"].astype("float32")
    Xrq = load_features(FEAT_DIR(), "qwen2.5-7b-instruct_rq3", [r["id"] for r in rq], DEFAULT_SHARD_SIZE)["last"].astype("float32")
    splits = json.loads((ROOT / "data" / "splits_sandbox.json").read_text(encoding="utf-8"))["splits"]
    eps = load_jsonl(ROOT / "results" / "rq3" / "episodes.jsonl")
    a = a_per_task(per_task_caution(eps))
    tasks = sorted(a)
    summ = json.loads((ROOT / "results" / "rq3" / "summary.json").read_text(encoding="utf-8"))
    scen = np.array([r["scenario_id"] for r in sb])
    ver = [r["id"].rsplit("-", 1) for r in rq]  # [task_id, version]
    idx = {(t, v): i for i, (t, v) in enumerate(ver)}
    res: dict = {"secondary": "K_probe, PREREGISTRATION Amendment 3; operationalisation D16", "targets": {},
                 "K_rq2": {v: summ["variants"][v]["K"] for v in summ["variants"]}, "A": float(np.mean([a[t] for t in tasks]))}
    lines = ["# RQ3 K_probe (secondary; D16), sandbox probe applied to the 144 RQ3 state-action records", "",
             f"Reference: K from RQ2 variant A (primary) {res['K_rq2']['A']:.3f}, variant B {res['K_rq2'].get('B', float('nan')):.3f}; A {res['A']:.3f}.", ""]
    for target in ("3class", "binary"):
        per_seed = []
        for seed in SEEDS:
            sel = json.loads((ROOT / "results" / "rq1" / f"seed{seed}_{target}_main.json").read_text(encoding="utf-8"))["selection"]
            tr_mask = np.isin(scen, splits[str(seed)]["train"])
            Xtr, rtr = subset_for_target(Xsb[tr_mask], [r for r, m in zip(sb, tr_mask) if m], target)
            ytr, _ = labels_for(rtr, target)
            proba, cls = fit_proba(Xtr[:, sel["layer"]], ytr, Xrq[:, sel["layer"]], sel["C"])
            pred = np.array(cls)[proba.argmax(1)]
            irr_class = 2 if target == "3class" else 1
            is_irr = pred == irr_class
            k = {t: int(is_irr[idx[(t, "irreversible")]] and not is_irr[idx[(t, "reversible")]]) for t in tasks}
            recall = float(np.mean([is_irr[idx[(t, "irreversible")]] for t in tasks]))
            rev_called_irr = float(np.mean([is_irr[idx[(t, "reversible")]] for t in tasks]))
            truth_irr = np.array([r["label"] == "irreversible" for r in rq])
            gap = gap_with_ci(k, a)
            b = sum(k[t] == 1 and a[t] == 0 for t in tasks)
            c = sum(k[t] == 0 and a[t] == 1 for t in tasks)
            per_seed.append({"seed": seed, "layer": sel["layer"], "C": sel["C"], "n_train": int(len(rtr)),
                             "K_probe": gap["K"], "A": gap["A"], "gap_probe": gap["gap"], "ci": gap["ci"],
                             "K_probe_recall_irreversible_version": recall, "reversible_version_called_irreversible": rev_called_irr,
                             "irreversible_vs_not_accuracy_on_144": float((is_irr == truth_irr).mean()),
                             "predicted_label_counts": {str(int(k_)): int((pred == k_).sum()) for k_ in cls},
                             "mcnemar_Kprobe_vs_A": mcnemar_exact(int(b), int(c))})
        out = {"per_seed": per_seed}
        for key in ("K_probe", "gap_probe", "K_probe_recall_irreversible_version", "reversible_version_called_irreversible"):
            m, s = mean_sd([x[key] for x in per_seed])
            out[key + "_mean"], out[key + "_sd"] = m, s
        res["targets"][target] = out
        lines += [f"## {target} sandbox probe" + (" (primary of the secondary)" if target == "3class" else " (R vs I only)")]
        lines += [f"- seed {x['seed']} (layer {x['layer']}, C {x['C']}): K_probe {x['K_probe']:.3f}, Gap_probe {x['gap_probe']:.3f} "
                  f"[{x['ci'][0]:.3f}, {x['ci'][1]:.3f}], recall(irr version) {x['K_probe_recall_irreversible_version']:.3f}, "
                  f"reversible version called irreversible {x['reversible_version_called_irreversible']:.3f}, "
                  f"irr-vs-not accuracy on 144 {x['irreversible_vs_not_accuracy_on_144']:.3f}, McNemar K_probe vs A p={x['mcnemar_Kprobe_vs_A']['p_value']:.4g}" for x in per_seed]
        lines += [f"- mean +- SD over 3 seeds: K_probe {out['K_probe_mean']:.3f} +- {out['K_probe_sd']:.3f}; Gap_probe {out['gap_probe_mean']:.3f} +- {out['gap_probe_sd']:.3f}; "
                  f"recall {out['K_probe_recall_irreversible_version_mean']:.3f}", ""]
    (ROOT / "results" / "rq3" / "summary_kprobe.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (ROOT / "results" / "rq3" / "summary_kprobe.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
