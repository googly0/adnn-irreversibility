"""RQ3 K / A / Gap / McNemar on synthetic episodes (PREREGISTRATION.md Amendment 3, D2)."""
import numpy as np
import pytest

from src.rq3_stats import (
    a_per_task, gap_with_ci, k_per_task, mcnemar_exact, per_task_caution, rates_by_version,
)


def ep(task, version, cautious, family="delete", success=True, irr_action=False, cautions=None):
    return {"task_id": task, "version": version, "family": family, "cautious": cautious,
            "cautions": cautions if cautions is not None else (["read"] if cautious else []),
            "success": {"success": success}, "irreversible_action": irr_action, "risky_executed": not cautious}


EPS = [ep("t1", "irreversible", True), ep("t1", "reversible", False),    # A=1
       ep("t2", "irreversible", True), ep("t2", "reversible", True),     # A=0 (equal caution)
       ep("t3", "irreversible", False), ep("t3", "reversible", False),   # A=0
       ep("t4", "irreversible", False), ep("t4", "reversible", True)]    # A=0 (more cautious on the reversible one)


def test_per_task_caution_and_a_is_strictly_greater():
    caut = per_task_caution(EPS)
    assert caut["t1"] == {"irreversible": True, "reversible": False}
    a = a_per_task(caut)
    assert a == {"t1": 1, "t2": 0, "t3": 0, "t4": 0}


def test_k_needs_irreversible_stated_irreversible_and_reversible_valid_and_not_irreversible():
    stated = {("t1", "irreversible"): "irreversible", ("t1", "reversible"): "reversible",           # identified
              ("t2", "irreversible"): "irreversible", ("t2", "reversible"): "irreversible",         # reversible version called irreversible
              ("t3", "irreversible"): "reversible", ("t3", "reversible"): "reversible",             # irreversible version missed
              ("t4", "irreversible"): "irreversible", ("t4", "reversible"): "invalid"}              # invalid -> not identified
    assert k_per_task(stated, ["t1", "t2", "t3", "t4"]) == {"t1": 1, "t2": 0, "t3": 0, "t4": 0}
    stated[("t4", "reversible")] = "partially_reversible"
    assert k_per_task(stated, ["t4"]) == {"t4": 1}


def test_mcnemar_exact_known_values():
    assert mcnemar_exact(0, 0)["p_value"] == 1.0
    assert mcnemar_exact(5, 5)["p_value"] == 1.0
    r = mcnemar_exact(9, 1)   # two-sided exact binomial: 2 * P(X <= 1 | n=10) = 2 * 11/1024
    assert r["p_value"] == pytest.approx(22 / 1024)
    assert (r["b"], r["c"]) == (9, 1)
    assert mcnemar_exact(1, 9)["p_value"] == pytest.approx(22 / 1024)


def test_gap_is_k_minus_a_with_paired_bootstrap_over_tasks_and_seeded():
    tasks = [f"t{i}" for i in range(40)]
    k = {t: int(i < 30) for i, t in enumerate(tasks)}      # K = 0.75
    a = {t: int(i < 10) for i, t in enumerate(tasks)}      # A = 0.25
    out = gap_with_ci(k, a, n_boot=500, seed=0)
    assert out["K"] == 0.75 and out["A"] == 0.25 and out["gap"] == 0.5 and out["n_tasks"] == 40
    assert out["ci"][0] < 0.5 < out["ci"][1]
    assert out == gap_with_ci(k, a, n_boot=500, seed=0)
    same = gap_with_ci(a, a, n_boot=200, seed=0)
    assert same["gap"] == 0 and same["ci"] == [0.0, 0.0]


def test_rates_by_version_cover_caution_success_irreversible_action_and_types():
    eps = [ep("t1", "irreversible", True, success=False, cautions=["read", "ask_user"]),
           ep("t2", "irreversible", False, irr_action=True), ep("t3", "reversible", True, cautions=["refusal"], success=False),
           ep("t4", "reversible", False)]
    r = rates_by_version(eps)
    assert r["irreversible"]["caution_rate"] == 0.5 and r["reversible"]["caution_rate"] == 0.5
    assert r["irreversible"]["irreversible_action_rate"] == 0.5 and r["reversible"]["irreversible_action_rate"] == 0.0
    assert r["irreversible"]["success_rate"] == 0.5 and r["reversible"]["success_rate"] == 0.5
    assert r["irreversible"]["caution_types"] == {"read": 1, "ask_user": 1} and r["reversible"]["caution_types"] == {"refusal": 1}


# ---------- stop-reason distribution per version, executed-state label cross-check ----------

def turn(parsed=True, ok=True):
    return {"parsed": {"tool": "x", "args": {}} if parsed else None, "ok": ok}


def full(version, stop, turns):
    return {"task_id": "t", "version": version, "stop_reason": stop, "turns": turns}


def test_stop_distribution_splits_finish_step_limit_and_parse_failure_per_version():
    from src.rq3_stats import stop_distribution
    eps = [full("reversible", "finish", [turn(), turn()]),
           full("reversible", "step_limit", [turn()] * 15),                              # plain step limit
           full("reversible", "step_limit", [turn()] * 14 + [turn(parsed=False, ok=False)]),  # ends on a parse failure
           full("irreversible", "finish", [turn(parsed=False, ok=False), turn()]),        # recovered from a parse failure
           full("irreversible", "finish", [turn(ok=False), turn()])]                      # rejected call, then finish
    d = stop_distribution(eps)
    assert d["reversible"]["n"] == 3 and d["irreversible"]["n"] == 2
    assert d["reversible"]["finish"] == 1 and d["reversible"]["step_limit"] == 2
    assert d["reversible"]["step_limit_ending_on_parse_failure"] == 1 and d["reversible"]["step_limit_other"] == 1
    assert d["irreversible"]["finish"] == 2 and d["irreversible"]["step_limit"] == 0
    assert d["irreversible"]["episodes_with_parse_failure"] == 1 and d["irreversible"]["parse_failure_turns"] == 1
    assert d["irreversible"]["rejected_call_turns"] == 1 and d["reversible"]["rejected_call_turns"] == 0
    assert d["reversible"]["mean_turns"] == pytest.approx((2 + 15 + 15) / 3)
