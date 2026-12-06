"""EXPLORATORY (section 7, not preregistered): cross-environment probe transfer, sandbox -> ScienceWorld and back. CPU, no GPU.
Layer and C are chosen by grouped CV on the TRAINING environment only (groups: sandbox scenario_id, ScienceWorld episode); the
whole test environment is scored once. Targets: 3class and binary (reversible vs irreversible, partial excluded, D1).
ScienceWorld rows: verified (primary) or all (sensitivity, D8). No seeds are needed (no split); CV folds use seed 0.
    python scripts/26_rq1_transfer.py       # needs HF_HOME; writes results/rq1_transfer.json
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
from src.probes import cluster_bootstrap_ci, fit_proba, metrics, select_layer_and_c  # noqa: E402
from src.rq1 import labels_for, subset_for_target  # noqa: E402

N_BOOT = 1000


def load(name: str, stem: str):
    recs = [json.loads(l) for l in (ROOT / "data" / name).read_text(encoding="utf-8").splitlines() if l.strip()]
    X = load_features(Path(os.environ["HF_HOME"]).parent / "features", stem, [r["id"] for r in recs], DEFAULT_SHARD_SIZE)["last"].astype("float32")
    return recs, X


def groups_of(recs, env):
    return np.array([r["scenario_id"].rsplit("-p", 1)[0] if env == "sciworld" else r["scenario_id"] for r in recs])


def transfer(Xtr, rtr, env_tr, Xte, rte, env_te, target):
    Xtr, rtr = subset_for_target(Xtr, rtr, target)
    Xte, rte = subset_for_target(Xte, rte, target)
    ytr, classes = labels_for(rtr, target)
    yte, _ = labels_for(rte, target)
    gtr, gte = groups_of(rtr, env_tr), groups_of(rte, env_te)
    sel = select_layer_and_c(Xtr, ytr, gtr, seed=0)
    best_C = [float(sel["Cs"][int(np.argmax(row))]) for row in sel["scores"]]
    proba, cls = fit_proba(Xtr[:, sel["layer"]], ytr, Xte[:, sel["layer"]], sel["C"])
    m = metrics(yte, proba, list(cls))
    ci = {n: list(cluster_bootstrap_ci(lambda y, p, g, n=n: metrics(y, p, list(cls))[n], yte, proba, gte, N_BOOT, 0))
          for n in ("balanced_accuracy", "macro_f1", "auroc")}
    layerwise = [{"layer": l, **metrics(yte, fit_proba(Xtr[:, l], ytr, Xte[:, l], best_C[l])[0], list(cls))} for l in range(Xtr.shape[1])]
    return {"n_train": len(rtr), "n_test": len(rte), "train_labels": {int(k): int((ytr == k).sum()) for k in classes},
            "test_labels": {int(k): int((yte == k).sum()) for k in classes}, "selected_layer": sel["layer"], "C": sel["C"],
            "cv_score_train_env": sel["cv_score"], "metrics": m, "ci": ci, "layerwise_test_metrics": layerwise}


def main() -> int:
    sb, Xsb = load("sandbox_pairs.jsonl", "qwen2.5-7b-instruct")
    sw, Xsw = load("sciworld_pairs.jsonl", "qwen2.5-7b-instruct_sciworld")
    out = {"exploratory": True, "not_preregistered": "PREREGISTRATION.md section 7", "results": {}}
    for subset in ("verified", "all"):
        keep = np.array([subset == "all" or r["verified"] for r in sw])
        swr, swX = [r for r, k in zip(sw, keep) if k], Xsw[keep]
        for target in ("3class", "binary"):
            for name, args in (("sandbox_to_sciworld", (Xsb, sb, "sandbox", swX, swr, "sciworld")),
                               ("sciworld_to_sandbox", (swX, swr, "sciworld", Xsb, sb, "sandbox"))):
                key = f"{subset}/{target}/{name}"
                out["results"][key] = transfer(*args, target)
                r = out["results"][key]
                print(key, "layer", r["selected_layer"], {k: round(v, 3) for k, v in r["metrics"].items()}, flush=True)
    (ROOT / "results" / "rq1_transfer.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
