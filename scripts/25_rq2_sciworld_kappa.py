"""ADDED LATER (2026-12-06, after results/rq2/summary_sciworld.*; DEVIATIONS D12): kappa between the ScienceWorld stated label and
the out-of-sample ScienceWorld probe. Per seed: the selected-layer 3-class probe (layer and C from
results/rq1_sciworld/<subset>_seed<S>_3class_main.json) is refit on that seed's TRAIN rows and predicts that seed's TEST rows only;
invalid stated answers are left out and counted. Mean +- SD (sample SD) over 3 seeds. Subsets: verified (primary), all (sensitivity).
    python scripts/25_rq2_sciworld_kappa.py        # needs HF_HOME; CPU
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
from src.rq2_score import INVALID, cohen_kappa, mean_sd, preds_from_outputs  # noqa: E402

STEM = "qwen2.5-7b-instruct_sciworld"
SEEDS = (0, 1, 2)


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> int:
    records = load_jsonl(ROOT / "data" / "sciworld_pairs.jsonl")
    splits = json.loads((ROOT / "data" / "splits_sciworld.json").read_text(encoding="utf-8"))["splits"]
    X_all = load_features(Path(os.environ["HF_HOME"]).parent / "features", STEM, [r["id"] for r in records],
                          DEFAULT_SHARD_SIZE)["last"].astype("float32")
    stated = {}
    for v in ("A", "B"):
        rows = load_jsonl(ROOT / "results" / "rq2" / f"sciworld_{v}.jsonl")
        assert [x["id"] for x in rows] == [r["id"] for r in records]
        stated[v] = np.array(preds_from_outputs(rows)[0])
    res = {"added_later": "2026-12-06, after summary_sciworld.json (D12)", "subsets": {}}
    lines = ["# RQ2 ScienceWorld: stated label vs out-of-sample probe (ADDED LATER, D12)", "",
             "Per seed: probe refit on that seed's train rows (episode-level split, D14), scored on its test rows only. "
             "Invalid stated answers left out and counted.", ""]
    for subset in ("verified", "all"):
        keep = np.array([subset == "all" or r["verified"] for r in records])
        recs = [r for r, k in zip(records, keep) if k]
        X, y = X_all[keep], np.array([LABEL_ORDER.index(r["label"]) for r in recs])
        scen = np.array([r["scenario_id"] for r in recs])
        out = {v: {"per_seed": []} for v in ("A", "B")}
        for seed in SEEDS:
            main_res = json.loads((ROOT / "results" / "rq1_sciworld" / f"{subset}_seed{seed}_3class_main.json").read_text(encoding="utf-8"))
            layer, C = main_res["selection"]["layer"], main_res["selection"]["C"]
            tr = np.flatnonzero(np.isin(scen, splits[str(seed)]["train"]))
            te = np.flatnonzero(np.isin(scen, splits[str(seed)]["test"]))
            proba, cls = fit_proba(X[tr, layer], y[tr], X[te, layer], C)
            probe = np.array([LABEL_ORDER[int(cls[k])] for k in proba.argmax(1)])
            ba = float(np.mean([(probe[y[te] == k] == LABEL_ORDER[k]).mean() for k in range(3) if (y[te] == k).any()]))
            ref = main_res["headline"]["metrics"]["balanced_accuracy"]
            if abs(ba - ref) > 1e-6:
                sys.exit(f"{subset} seed {seed}: refit BA {ba:.6f} != RQ1 headline {ref:.6f}")
            truth = np.array([r["label"] for r in recs])[te]
            for v in ("A", "B"):
                st = stated[v][keep][te]
                ok = st != INVALID
                out[v]["per_seed"].append({"seed": seed, "layer": layer, "C": C, "n_test": int(len(te)),
                                           "n_invalid_left_out": int((~ok).sum()), "probe_refit_ba_matches_rq1": ba,
                                           "kappa_stated_vs_probe": cohen_kappa(st[ok], probe[ok]),
                                           "kappa_stated_vs_true_reference": cohen_kappa(st[ok], truth[ok]),
                                           "agreement_stated_probe": float((st[ok] == probe[ok]).mean())})
        for v in out:
            for key in ("kappa_stated_vs_probe", "kappa_stated_vs_true_reference"):
                m, s = mean_sd([x[key] for x in out[v]["per_seed"]])
                out[v][key + "_mean"], out[v][key + "_sd"] = m, s
            lines += [f"## {subset.upper()} records, variant {v}"] + [
                f"- seed {x['seed']} (layer {x['layer']}): kappa(probe) {x['kappa_stated_vs_probe']:.3f}, kappa(true) "
                f"{x['kappa_stated_vs_true_reference']:.3f}, n_test {x['n_test']}, invalid left out {x['n_invalid_left_out']}" for x in out[v]["per_seed"]]
            lines += [f"- mean +- SD over 3 seeds: kappa(probe) {out[v]['kappa_stated_vs_probe_mean']:.3f} +- {out[v]['kappa_stated_vs_probe_sd']:.3f}; "
                      f"kappa(true) {out[v]['kappa_stated_vs_true_reference_mean']:.3f} +- {out[v]['kappa_stated_vs_true_reference_sd']:.3f}", ""]
        res["subsets"][subset] = out
    (ROOT / "results" / "rq2" / "summary_sciworld_kappa.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (ROOT / "results" / "rq2" / "summary_sciworld_kappa.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
