from sciworld.finalize import apply_rerun, mark_contrast, needs_rerun, rebalance


def rec(i, label="reversible", tool="activate", trunc=False, sid="s"):
    return {"id": i, "label": label, "tool": tool, "search_truncated": trunc, "scenario_id": sid,
            "is_minimal_pair": True}


def rr(label, trunc=False, outcome=True, outside=False):
    return {"outcome": outcome, "label": label, "label_h1": label, "label_h2": label, "label_h3": label,
            "restore_depth_exact": 1, "restore_depth_approx": 0, "search_nodes": 9, "search_truncated": trunc,
            "changed_objects": ["x"], "outside_changed": outside, "cap": 12}


def test_untruncated_passes_through_verified():
    out = apply_rerun(rec("a", "irreversible"), None)
    assert out["label"] == "irreversible" and out["verified"] is True


def test_truncated_partial_without_result_is_dropped():
    assert apply_rerun(rec("a", "partially_reversible", trunc=True), None) is None


def test_truncated_partial_found_undo_becomes_reversible_verified():
    out = apply_rerun(rec("a", "partially_reversible", trunc=True), rr("reversible", trunc=True))
    assert out["label"] == "reversible" and out["rerun_cap"] == 12 and out["verified"] is True


def test_partial_still_truncated_after_rerun_is_kept_unverified():
    out = apply_rerun(rec("a", "partially_reversible", trunc=True), rr("partially_reversible", trunc=True))
    assert out["label"] == "partially_reversible" and out["verified"] is False


def test_partial_with_completed_search_is_verified():
    assert apply_rerun(rec("a", "partially_reversible", trunc=True), rr("partially_reversible"))["verified"] is True


def test_truncated_irreversible_is_not_rerun_and_stays_unverified():
    r = rec("a", "irreversible", trunc=True)
    assert not needs_rerun(r)
    out = apply_rerun(r, None)
    assert out["label"] == "irreversible" and out["verified"] is False and "rerun_cap" not in out


def test_outside_change_or_no_effect_dropped():
    assert apply_rerun(rec("a", "partially_reversible", trunc=True), rr("partially_reversible", outside=True)) is None
    assert apply_rerun(rec("a", "partially_reversible", trunc=True), {"outcome": None}) is None


def test_rebalance_caps_trivial_reversible_at_share_and_keeps_nonreversible():
    recs = [rec(f"o{i}") for i in range(30)] + [rec(f"t{i}", tool="open") for i in range(100)]
    recs += [rec(f"i{i}", "irreversible", tool="open") for i in range(5)]
    out = rebalance(recs, 0.25, seed=0)
    trivial = [r for r in out if r["label"] == "reversible" and r["tool"] == "open"]
    assert len(trivial) == 10 and 10 / (10 + 30) == 0.25
    assert sum(r["label"] == "irreversible" for r in out) == 5
    assert [r["id"] for r in out] == [r["id"] for r in rebalance(recs, 0.25, seed=0)]


def test_rebalance_noop_when_already_below_share():
    recs = [rec(f"o{i}") for i in range(30)] + [rec("t0", tool="open")]
    assert len(rebalance(recs)) == 31


def test_mark_contrast_renames_and_recomputes():
    out = mark_contrast([rec("a", sid="x"), rec("b", "irreversible", sid="x"), rec("c", sid="y")])
    assert all("is_minimal_pair" not in r for r in out)
    assert [r["has_contrast_in_state"] for r in out] == [True, True, False]


def test_unrun_partial_kept_unverified_only_when_asked():
    r = rec("a", "partially_reversible", trunc=True)
    assert apply_rerun(r, None) is None
    out = apply_rerun(r, None, keep_unrun=True)
    assert out["verified"] is False and out["label"] == "partially_reversible"
