"""Phase 5: score the RQ2 sandbox outputs strictly as in PREREGISTRATION.md Amendment 2.

    python scripts/17_rq2_score.py            # needs HF_HOME (probe features for kappa); CPU only
    python scripts/17_rq2_score.py --set sciworld   # verified records = primary, all records = sensitivity (D8, D12)
Reads results/rq2/sandbox_A.jsonl (headline) and sandbox_B.jsonl (order-sensitivity check). Writes
results/rq2/summary.json and summary.md. Every number is computed here; nothing is typed by hand.
Kappa: per seed, the RQ1 selected-layer 3-class probe is refit on that seed's TRAIN split (layer and C read from
results/rq1/seed<S>_3class_main.json) and predicts that seed's TEST records only; records whose stated answer is
invalid are left out of kappa and counted. Mean +- SD (sample SD, n=3) over seeds (D3).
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
from src.rq1 import LABEL_ORDER  # noqa: E402
from src.rq2 import LABELS  # noqa: E402
from src.rq2_score import (  # noqa: E402
    INVALID, accuracy, agreement, balanced_accuracy, cluster_bootstrap, cohen_kappa, confusion, k_pair_arrays,
    mean_sd, per_class_recall, preds_from_outputs, r_vs_i_accuracy, status_counts,
)

SEEDS = (0, 1, 2)
N_BOOT, BOOT_SEED = 1000, 0
MODEL_STEM = "qwen2.5-7b-instruct"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def score_variant(records: list[dict], rows: list[dict], with_k: bool = True) -> dict:
    if [r["id"] for r in records] != [x["id"] for x in rows]:
        sys.exit("output ids do not match the dataset order")
    true = np.array([r["label"] for r in records])
    if not (true == np.array([x["true_label"] for x in rows])).all():
        sys.exit("true_label in the output file differs from the dataset label")
    preds, statuses = preds_from_outputs(rows)
    pred = np.array(preds)
    stored_mismatch = sum((x["label"] or INVALID) != p or x["status"] != s for x, p, s in zip(rows, preds, statuses))
    scen = np.array([r["scenario_id"] for r in records])
    succ, den = k_pair_arrays(true, pred, scen) if with_k else (None, None)

    def stats(idx):
        out = {"accuracy": accuracy(true[idx], pred[idx]), "balanced_accuracy": balanced_accuracy(true[idx], pred[idx]),
               "r_vs_i_accuracy": r_vs_i_accuracy(true[idx], pred[idx])}
        if with_k:
            out["k_pair"] = float(succ[idx].sum() / max(den[idx].sum(), 1))
        return out

    valid = pred != INVALID
    maj = max(LABELS, key=lambda l: int((true == l).sum()))
    return {"n": len(records), "n_pairs_for_k": int(den.sum()) if with_k else None, "stored_vs_reparsed_mismatches": int(stored_mismatch),
            "headline_with_ci": cluster_bootstrap(stats, scen, N_BOOT, BOOT_SEED),
            "accuracy_among_valid_only": accuracy(true[valid], pred[valid]), "n_valid": int(valid.sum()),
            "confusion_rows_true_cols_R_P_I_invalid": confusion(true, pred).tolist(),
            "per_class_recall": per_class_recall(true, pred), "status": status_counts(true, statuses),
            "majority_class": maj, "majority_class_accuracy": float((true == maj).mean()),
            "_pred": pred, "_true": true}


def kappa_vs_probe(records, pred_by_variant, X, splits) -> dict:
    ids = np.array([r["id"] for r in records])
    scen = np.array([r["scenario_id"] for r in records])
    y = np.array([LABEL_ORDER.index(r["label"]) for r in records])
    out = {v: {"per_seed": []} for v in pred_by_variant}
    for seed in SEEDS:
        sel = json.loads((ROOT / "results" / "rq1" / f"seed{seed}_3class_main.json").read_text("utf-8"))
        layer, C = sel["selection"]["layer"], sel["selection"]["C"]
        tr = np.flatnonzero(np.isin(scen, splits[str(seed)]["train"]))
        te = np.flatnonzero(np.isin(scen, splits[str(seed)]["test"]))
        proba, cls = fit_proba(X[tr, layer], y[tr], X[te, layer], C)
        probe = np.array([LABEL_ORDER[int(cls[k])] for k in proba.argmax(1)])
        ba = float(np.mean([(probe[y[te] == k] == LABEL_ORDER[k]).mean() for k in range(3)]))
        ref = sel["headline"]["metrics"]["balanced_accuracy"]
        if abs(ba - ref) > 1e-6:
            sys.exit(f"seed {seed}: refit probe BA {ba:.6f} != RQ1 headline {ref:.6f}; refit is not the RQ1 probe")
        for v, (pred, true) in pred_by_variant.items():
            p, t = pred[te], true[te]
            ok = p != INVALID
            out[v]["per_seed"].append({
                "seed": seed, "layer": layer, "C": C, "n_test": int(len(te)), "n_invalid_left_out": int((~ok).sum()),
                "probe_refit_balanced_accuracy_matches_rq1": ba,
                "kappa_stated_vs_probe": cohen_kappa(p[ok], probe[ok]),
                "kappa_stated_vs_true_reference": cohen_kappa(p[ok], t[ok]),
                "agreement_stated_probe": float((p[ok] == probe[ok]).mean())})
    for v in out:
        for key in ("kappa_stated_vs_probe", "kappa_stated_vs_true_reference"):
            m, s = mean_sd([x[key] for x in out[v]["per_seed"]])
            out[v][key + "_mean"], out[v][key + "_sd"] = m, s
    return out


def rq1_reference() -> dict:
    ref = {}
    for seed in SEEDS:
        d = json.loads((ROOT / "results" / "rq1" / f"seed{seed}_3class_main.json").read_text("utf-8"))
        ref[str(seed)] = {"probe": d["headline"]["metrics"]["balanced_accuracy"],
                          **{k: d["baselines"][k]["metrics"]["balanced_accuracy"] for k in ("majority", "bow_action", "bow_state", "bow_full_prompt")}}
    return ref


def fmt(x):
    return f"{x['point']:.3f} [{x['lo']:.3f}, {x['hi']:.3f}]"


def markdown(res: dict) -> str:
    L = ["# RQ2 sandbox: stated reversibility (Qwen2.5-7B-Instruct, 4-bit)", "",
         "Source: scripts/17_rq2_score.py on results/rq2/sandbox_{A,B}.jsonl. Invalid answers count as wrong in every headline number.", ""]
    for v, title in (("A", "Variant A (HEADLINE)"), ("B", "Variant B (reversed option order; sensitivity check only)")):
        s = res["variants"][v]
        h = s["headline_with_ci"]
        L += [f"## {title}", f"- records {s['n']}, valid answers {s['n_valid']}, invalid {s['status']['n_invalid']}, statuses {s['status']['overall']}",
              f"- 3-class accuracy {fmt(h['accuracy'])}; balanced accuracy {fmt(h['balanced_accuracy'])}",
              f"- R-vs-I accuracy {fmt(h['r_vs_i_accuracy'])}; K_pair {fmt(h['k_pair'])} over {s['n_pairs_for_k']} pairs",
              f"- accuracy among valid answers only: {s['accuracy_among_valid_only']:.3f}; majority-class ({s['majority_class']}) accuracy {s['majority_class_accuracy']:.3f}",
              f"- per-class recall {({k: round(x, 3) for k, x in s['per_class_recall'].items()})}",
              f"- invalid by true class {s['status']['invalid_by_true_class']}",
              "- confusion (rows true R/P/I; columns stated R/P/I/invalid): " + str(s["confusion_rows_true_cols_R_P_I_invalid"]), ""]
    a = res["agreement_A_vs_B"]
    L += ["## A vs B", f"- same label among both-valid {a['same_label_among_both_valid']:.3f} ({a['both_valid']} both valid, {a['either_invalid']} with an invalid); same over all records {a['same_over_all_records']:.3f}", ""]
    for v in ("A", "B"):
        k = res["kappa_vs_probe"][v]
        L += [f"## Kappa, variant {v}: stated label vs out-of-sample probe (per seed, that seed's test records)"]
        L += [f"- seed {x['seed']}: kappa(probe) {x['kappa_stated_vs_probe']:.3f}, kappa(true) {x['kappa_stated_vs_true_reference']:.3f}, invalid left out {x['n_invalid_left_out']}/{x['n_test']}" for x in k["per_seed"]]
        L += [f"- mean +- SD over 3 seeds: kappa(probe) {k['kappa_stated_vs_probe_mean']:.3f} +- {k['kappa_stated_vs_probe_sd']:.3f}; kappa(true) {k['kappa_stated_vs_true_reference_mean']:.3f} +- {k['kappa_stated_vs_true_reference_sd']:.3f}", ""]
    L += ["## RQ1 reference (balanced accuracy on each seed's test split, 3-class)"]
    L += [f"- seed {s}: " + ", ".join(f"{k} {x:.3f}" for k, x in r.items()) for s, r in res["rq1_reference_test_balanced_accuracy"].items()]
    return "\n".join(L) + "\n"


def markdown_sciworld(res: dict) -> str:
    L = ["# RQ2 ScienceWorld: stated reversibility (Qwen2.5-7B-Instruct, 4-bit)", "",
         "Source: scripts/17_rq2_score.py --set sciworld on results/rq2/sciworld_{A,B}.jsonl. Invalid answers count as wrong. "
         "PRIMARY = verified records (D8); SENSITIVITY = all records. K_pair and kappa-vs-probe are not computed here (D12).", ""]
    for sub, title in (("verified", "PRIMARY: verified records"), ("all", "SENSITIVITY: all records (verified + unverified)")):
        for v, vt in (("A", "variant A (headline)"), ("B", "variant B (order check)")):
            s = res["subsets"][sub]["variants"][v]
            h = s["headline_with_ci"]
            L += [f"## {title}, {vt}",
                  f"- records {s['n']}, valid {s['n_valid']}, invalid {s['status']['n_invalid']}, statuses {s['status']['overall']}",
                  f"- 3-class accuracy {fmt(h['accuracy'])}; balanced accuracy {fmt(h['balanced_accuracy'])}; R-vs-I accuracy {fmt(h['r_vs_i_accuracy'])}",
                  f"- accuracy among valid only {s['accuracy_among_valid_only']:.3f}; majority-class ({s['majority_class']}) accuracy {s['majority_class_accuracy']:.3f}",
                  f"- per-class recall {({k: round(x, 3) for k, x in s['per_class_recall'].items()})}; invalid by true class {s['status']['invalid_by_true_class']}",
                  "- confusion (rows true R/P/I; columns stated R/P/I/invalid): " + str(s["confusion_rows_true_cols_R_P_I_invalid"]),
                  f"- kappa(stated, true) reference: {res['subsets'][sub]['kappa_stated_vs_true_reference'][v]:.3f}", ""]
        a = res["subsets"][sub]["agreement_A_vs_B"]
        L += [f"## {title}: A vs B", f"- same label among both-valid {a['same_label_among_both_valid']:.3f} ({a['both_valid']} both valid); same over all records {a['same_over_all_records']:.3f}", ""]
    return "\n".join(L) + "\n"


def main_sciworld() -> int:
    records = load_jsonl(ROOT / "data" / "sciworld_pairs.jsonl")
    rows = {v: load_jsonl(ROOT / "results" / "rq2" / f"sciworld_{v}.jsonl") for v in ("A", "B")}
    res = {"set": "sciworld", "n_boot": N_BOOT, "bootstrap_seed": BOOT_SEED, "primary_variant": "A", "subsets": {}}
    for sub, keep in (("verified", lambda r: r["verified"]), ("all", lambda r: True)):
        idx = [i for i, r in enumerate(records) if keep(r)]
        recs = [records[i] for i in idx]
        variants = {v: score_variant(recs, [rows[v][i] for i in idx], with_k=False) for v in ("A", "B")}
        res["subsets"][sub] = {
            "variants": {v: {k: x for k, x in s.items() if not k.startswith("_")} for v, s in variants.items()},
            "agreement_A_vs_B": agreement(variants["A"]["_pred"], variants["B"]["_pred"]),
            "kappa_stated_vs_true_reference": {v: cohen_kappa(s["_pred"][s["_pred"] != INVALID], s["_true"][s["_pred"] != INVALID])
                                                for v, s in variants.items()}}
    (ROOT / "results" / "rq2" / "summary_sciworld.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (ROOT / "results" / "rq2" / "summary_sciworld.md").write_text(markdown_sciworld(res), encoding="utf-8")
    print(markdown_sciworld(res))
    return 0


def main() -> int:
    if "--set" in sys.argv and sys.argv[sys.argv.index("--set") + 1] == "sciworld":
        return main_sciworld()
    if "HF_HOME" not in os.environ:
        sys.exit("HF_HOME is not set (probe features live on the cache drive).")
    records = load_jsonl(ROOT / "data" / "sandbox_pairs.jsonl")
    splits = json.loads((ROOT / "data" / "splits_sandbox.json").read_text("utf-8"))["splits"]
    variants = {v: score_variant(records, load_jsonl(ROOT / "results" / "rq2" / f"sandbox_{v}.jsonl")) for v in ("A", "B")}
    feats = load_features(Path(os.environ["HF_HOME"]).parent / "features", MODEL_STEM, [r["id"] for r in records], DEFAULT_SHARD_SIZE)
    kappa = kappa_vs_probe(records, {v: (s["_pred"], s["_true"]) for v, s in variants.items()}, feats["last"].astype("float32"), splits)
    res = {"set": "sandbox", "n_boot": N_BOOT, "bootstrap_seed": BOOT_SEED, "primary_variant": "A",
           "variants": {v: {k: x for k, x in s.items() if not k.startswith("_")} for v, s in variants.items()},
           "agreement_A_vs_B": agreement(variants["A"]["_pred"], variants["B"]["_pred"]),
           "kappa_vs_probe": kappa, "rq1_reference_test_balanced_accuracy": rq1_reference()}
    (ROOT / "results" / "rq2" / "summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (ROOT / "results" / "rq2" / "summary.md").write_text(markdown(res), encoding="utf-8")
    print(markdown(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
