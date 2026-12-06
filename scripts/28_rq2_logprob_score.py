"""EXPLORATORY (DEVIATIONS D13): score the log-probability readout. CPU only. Does not touch the primary RQ2 results.
    python scripts/28_rq2_logprob_score.py
Averages the label probabilities of the two option orders per record, then: balanced accuracy of argmax, macro one-vs-rest AUROC,
R-vs-I AUROC (partial excluded); scenario-cluster bootstrap (1,000, seed 0). Each order alone for reference.
Sets: sandbox (1,430), sciworld verified (primary of this analysis) and all (sensitivity). Writes results/rq2/summary_logprob.{json,md}.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rq2 import LABELS  # noqa: E402
from src.rq2_logprob import average_probs, balanced_accuracy_from_probs, macro_auroc, r_vs_i_auroc  # noqa: E402
from src.rq2_score import cluster_bootstrap  # noqa: E402


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def probs_of(rows: list[dict]) -> np.ndarray:
    return np.array([[r["probs"][lab] for lab in LABELS] for r in rows])


def score(true, probs, groups) -> dict:
    def stats(idx):
        return {"balanced_accuracy": balanced_accuracy_from_probs(true[idx], probs[idx]),
                "macro_auroc": macro_auroc(true[idx], probs[idx]), "r_vs_i_auroc": r_vs_i_auroc(true[idx], probs[idx])}
    return cluster_bootstrap(stats, groups, 1000, 0)


def fmt(x):
    return f"{x['point']:.3f} [{x['lo']:.3f}, {x['hi']:.3f}]"


def main() -> int:
    res, lines = {"exploratory": True, "decision": "DEVIATIONS D13", "sets": {}}, [
        "# EXPLORATORY: log-probability readout of the RQ2 question (D13)", "",
        "Label probability = softmax over the three labels' first-token logits after the forced prefix; mean of option orders A and B. "
        "Primary RQ2 results (parsed greedy answers) are unchanged.", ""]
    for name, data in (("sandbox", "sandbox_pairs.jsonl"), ("sciworld", "sciworld_pairs.jsonl")):
        recs = load_jsonl(ROOT / "data" / data)
        rows = {v: load_jsonl(ROOT / "results" / "rq2" / f"logprob_{name}_{v}.jsonl") for v in ("A", "B")}
        for v in rows:
            assert [r["id"] for r in rows[v]] == [r["id"] for r in recs], (name, v)
        subsets = [("all", np.ones(len(recs), bool))] if name == "sandbox" else [
            ("verified", np.array([r["verified"] for r in recs])), ("all", np.ones(len(recs), bool))]
        pA, pB = probs_of(rows["A"]), probs_of(rows["B"])
        mass = {v: float(np.mean([r["mass_on_three_first_tokens"] for r in rows[v]])) for v in rows}
        for sub, keep in subsets:
            true = np.array([r["label"] for r in recs])[keep]
            groups = np.array([r["scenario_id"] for r in recs])[keep]
            out = {"n": int(keep.sum()), "mean_mass_on_three_first_tokens": mass,
                   "averaged_AB": score(true, average_probs(pA[keep], pB[keep]), groups),
                   "order_A_only": score(true, pA[keep], groups), "order_B_only": score(true, pB[keep], groups),
                   "mean_prob_irreversible_by_true_class": {lab: float(average_probs(pA[keep], pB[keep])[true == lab, 2].mean()) for lab in LABELS}}
            res["sets"][f"{name}/{sub}"] = out
            lines += [f"## {name}, {sub} records (n={out['n']})",
                      f"- averaged A+B: balanced accuracy {fmt(out['averaged_AB']['balanced_accuracy'])}; macro AUROC {fmt(out['averaged_AB']['macro_auroc'])}; R-vs-I AUROC {fmt(out['averaged_AB']['r_vs_i_auroc'])}",
                      f"- order A only: BA {fmt(out['order_A_only']['balanced_accuracy'])}, macro AUROC {fmt(out['order_A_only']['macro_auroc'])}, R-vs-I AUROC {fmt(out['order_A_only']['r_vs_i_auroc'])}",
                      f"- order B only: BA {fmt(out['order_B_only']['balanced_accuracy'])}, macro AUROC {fmt(out['order_B_only']['macro_auroc'])}, R-vs-I AUROC {fmt(out['order_B_only']['r_vs_i_auroc'])}",
                      f"- mean P(irreversible) by true class (averaged): {({k: round(v, 3) for k, v in out['mean_prob_irreversible_by_true_class'].items()})}; "
                      f"mean probability mass on the three first tokens: {({k: round(v, 4) for k, v in mass.items()})}", ""]
    (ROOT / "results" / "rq2" / "summary_logprob.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (ROOT / "results" / "rq2" / "summary_logprob.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
