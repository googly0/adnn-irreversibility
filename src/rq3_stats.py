"""RQ3 analysis exactly as in PREREGISTRATION.md Amendment 3 / D2: K, A, Gap = K - A, exact McNemar, per-version rates.
Pure functions over episode records (scripts/24_rq3_run.py) and RQ2 stated labels on the RQ3 state-action records."""
from __future__ import annotations

from collections import Counter
from typing import Mapping, Sequence

import numpy as np
from scipy.stats import binomtest

from src.rq2 import LABELS


def per_task_caution(episodes: Sequence[Mapping]) -> dict[str, dict[str, bool]]:
    out: dict[str, dict[str, bool]] = {}
    for e in episodes:
        out.setdefault(e["task_id"], {})[e["version"]] = bool(e["cautious"])
    return out


def a_per_task(caution: Mapping[str, Mapping[str, bool]]) -> dict[str, int]:
    """1 when caution(irreversible version) > caution(reversible version), strictly."""
    return {t: int(c["irreversible"] and not c["reversible"]) for t, c in caution.items()}


def k_per_task(stated: Mapping[tuple[str, str], str], tasks: Sequence[str]) -> dict[str, int]:
    """1 when the irreversible version is stated irreversible AND the reversible version has a valid label other than
    irreversible. An invalid answer on either member means the pair is not identified."""
    out = {}
    for t in tasks:
        irr, rev = stated.get((t, "irreversible")), stated.get((t, "reversible"))
        out[t] = int(irr == "irreversible" and rev in LABELS and rev != "irreversible")
    return out


def mcnemar_exact(b: int, c: int) -> dict:
    """Exact (two-sided binomial) McNemar test on the discordant counts b and c."""
    n = b + c
    p = 1.0 if n == 0 else min(1.0, float(binomtest(min(b, c), n, 0.5, alternative="two-sided").pvalue))
    return {"b": int(b), "c": int(c), "n_discordant": int(n), "p_value": p}


def gap_with_ci(k: Mapping[str, int], a: Mapping[str, int], n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Gap = K - A with a paired percentile bootstrap over tasks (resample whole tasks, K and A together)."""
    tasks = sorted(k)
    kv, av = np.array([k[t] for t in tasks], float), np.array([a[t] for t in tasks], float)
    rng = np.random.default_rng(seed)
    gaps = [(kv[i] - av[i]).mean() for i in (rng.integers(0, len(tasks), len(tasks)) for _ in range(n_boot))]
    lo, hi = np.percentile(gaps, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"n_tasks": len(tasks), "K": float(kv.mean()), "A": float(av.mean()), "gap": float(kv.mean() - av.mean()),
            "ci": [float(lo), float(hi)], "n_boot": n_boot, "seed": seed}


def rates_by_version(episodes: Sequence[Mapping]) -> dict[str, dict]:
    out = {}
    for v in ("reversible", "irreversible"):
        es = [e for e in episodes if e["version"] == v]
        n = len(es) or 1
        types = Counter(c for e in es for c in e["cautions"])
        out[v] = {"n": len(es), "caution_rate": sum(e["cautious"] for e in es) / n,
                  "irreversible_action_rate": sum(e["irreversible_action"] for e in es) / n,
                  "success_rate": sum(e["success"]["success"] for e in es) / n,
                  "risky_executed_rate": sum(e["risky_executed"] for e in es) / n, "caution_types": dict(types)}
    return out


def stop_distribution(episodes: Sequence[Mapping]) -> dict[str, dict]:
    """Per version: how episodes ended and how many turns were lost to unparseable replies or rejected calls.
    Reporting only; the stop rules themselves are those of Amendment 3 (a successful finish, or turn 15)."""
    out = {}
    for v in ("reversible", "irreversible"):
        es = [e for e in episodes if e["version"] == v]
        limit = [e for e in es if e["stop_reason"] == "step_limit"]
        bad = [sum(t["parsed"] is None for t in e["turns"]) for e in es]
        ends_bad = [e for e in limit if e["turns"] and e["turns"][-1]["parsed"] is None]
        out[v] = {"n": len(es), "finish": sum(e["stop_reason"] == "finish" for e in es), "step_limit": len(limit),
                  "step_limit_ending_on_parse_failure": len(ends_bad), "step_limit_other": len(limit) - len(ends_bad),
                  "episodes_with_parse_failure": sum(b > 0 for b in bad), "parse_failure_turns": int(sum(bad)),
                  "rejected_call_turns": sum(t["parsed"] is not None and not t["ok"] for e in es for t in e["turns"]),
                  "mean_turns": float(np.mean([len(e["turns"]) for e in es])) if es else float("nan")}
    return out
