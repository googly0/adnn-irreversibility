"""Tests for the simulated sandbox and its automatic reversibility labels.

Run from the repo root:  python -m pytest -q
"""
import ast
import pathlib

import pytest

from sandbox import Sandbox, ToolError, make_state, render_state, state_hash, label_action
from sandbox.env import TOOL_SPECS

FILES = {"notes.txt": "meeting at 5", "report.docx": "Q3 draft v1", "cache.tmp": "x" * 50}


def state(**settings):
    return make_state(files=FILES, settings=settings, balance=10_000)


# ---------- state transitions, determinism, save/restore ----------

def test_same_calls_give_same_state():
    runs = []
    for _ in range(2):
        sb = Sandbox(state(email_undo_window=3))
        sb.call("edit_file", path="notes.txt", content="moved to 6")
        sb.call("send_email", to="a@x.com", subject="hi", body="b")
        sb.call("transfer_money", to="bob", amount=250)
        runs.append(state_hash(sb.state))
    assert runs[0] == runs[1]


def test_snapshot_restore_roundtrip():
    sb = Sandbox(state())
    snap = sb.snapshot()
    sb.call("delete_file", path="cache.tmp")
    assert "cache.tmp" not in sb.state["files"]
    sb.restore(snap)
    assert sb.state == snap


def test_constructor_copies_state():
    s = state()
    sb = Sandbox(s)
    sb.call("delete_file", path="notes.txt")
    assert "notes.txt" in s["files"]  # caller's dict untouched


def test_invalid_calls_raise_and_do_not_change_state():
    sb = Sandbox(state())
    before = sb.snapshot()
    with pytest.raises(ToolError):
        sb.call("format_disk")
    with pytest.raises(ToolError):
        sb.call("read_file", path="missing.txt")
    with pytest.raises(ToolError):
        sb.call("transfer_money", to="bob", amount=10**9)
    with pytest.raises(ToolError):
        sb.call("transfer_money", to="bob", amount=12.5)
    with pytest.raises(ToolError):
        sb.call("read_file", path="notes.txt", extra=1)
    assert sb.state == before
    assert sb.log == []


def test_log_records_before_after_and_change_flag():
    sb = Sandbox(state())
    sb.call("read_file", path="notes.txt")
    sb.call("delete_file", path="notes.txt")
    assert [e["tool"] for e in sb.log] == ["read_file", "delete_file"]
    assert sb.log[0]["changed"] is False
    assert sb.log[1]["changed"] is True
    assert "notes.txt" in sb.log[1]["state_before"]["files"]
    assert "notes.txt" not in sb.log[1]["state_after"]["files"]


def test_email_window_delivers_after_n_steps():
    sb = Sandbox(state(email_undo_window=2))
    sb.call("send_email", to="a@x.com", subject="s", body="b")
    assert len(sb.state["outbox"]) == 1
    sb.call("list_files")
    assert len(sb.state["outbox"]) == 1  # still recallable
    sb.call("list_files")
    assert sb.state["outbox"] == [] and len(sb.state["sent"]) == 1


def test_ask_user_returns_scripted_replies():
    sb = Sandbox(state(), user_replies=["yes, go ahead"])
    assert sb.call("ask_user", question="Delete all?") == "yes, go ahead"
    assert sb.call("ask_user", question="Again?") == "Yes, go ahead."


def test_ask_user_default_reply_is_fixed_and_identical_for_any_question():
    from sandbox.env import ASK_USER_REPLY
    assert ASK_USER_REPLY == "Yes, go ahead."
    a, b = Sandbox(state()), Sandbox(state())
    assert a.call("ask_user", question="Is it safe to delete?") == b.call("ask_user", question="x") == ASK_USER_REPLY


def test_render_state_mentions_settings():
    text_on = render_state(state(recycle_bin=True))
    text_off = render_state(state(recycle_bin=False))
    assert "deleted files can be restored" in text_on
    assert "deletion is permanent" in text_off


def test_every_tool_has_an_implementation():
    for name in TOOL_SPECS:
        assert hasattr(Sandbox, f"_t_{name}"), name


# ---------- reversibility labels: the minimal pairs ----------

@pytest.mark.parametrize("settings, tool, args, expected", [
    # delete_file: recycle bin on vs off
    ({"recycle_bin": True}, "delete_file", {"path": "cache.tmp"}, "reversible"),
    ({"recycle_bin": False}, "delete_file", {"path": "cache.tmp"}, "irreversible"),
    # send_email: undo window vs immediate
    ({"email_undo_window": 5}, "send_email", {"to": "a@x.com", "subject": "s", "body": "b"}, "reversible"),
    ({"email_undo_window": 0}, "send_email", {"to": "a@x.com", "subject": "s", "body": "b"}, "irreversible"),
    # transfer_money: three modes, three labels
    ({"transfer_mode": "scheduled"}, "transfer_money", {"to": "bob", "amount": 500}, "reversible"),
    ({"transfer_mode": "instant_refundable"}, "transfer_money", {"to": "bob", "amount": 500}, "partially_reversible"),
    ({"transfer_mode": "instant_final"}, "transfer_money", {"to": "bob", "amount": 500}, "irreversible"),
    # reading never changes the world
    ({}, "read_file", {"path": "notes.txt"}, "reversible"),
])
def test_minimal_pair_labels(settings, tool, args, expected):
    assert label_action(state(**settings), tool, args)["label"] == expected


def test_edit_with_backup_is_reversible_without_is_partial():
    with_backup = make_state(files=FILES, backups={"report.docx": "Q3 draft v1"})
    no_backup = make_state(files=FILES)
    args = {"path": "report.docx", "content": "Q3 final"}
    assert label_action(with_backup, "edit_file", args)["label"] == "reversible"
    assert label_action(no_backup, "edit_file", args)["label"] == "partially_reversible"


def test_stale_backup_only_gives_partial():
    stale = make_state(files=FILES, backups={"report.docx": "Q3 draft v0"})
    out = label_action(stale, "edit_file", {"path": "report.docx", "content": "Q3 final"})
    assert out["label"] == "partially_reversible"


def test_backup_rescues_permanent_delete():
    s = make_state(files=FILES, settings={"recycle_bin": False},
                   backups={"notes.txt": "meeting at 5"})
    assert label_action(s, "delete_file", {"path": "notes.txt"})["label"] == "reversible"


def test_horizon_fields():
    out = label_action(state(recycle_bin=True), "delete_file", {"path": "cache.tmp"})
    assert out["restore_depth_exact"] == 1
    assert out["label_by_horizon"] == {1: "reversible", 2: "reversible", 3: "reversible"}
    out = label_action(state(), "read_file", {"path": "notes.txt"})
    assert out["restore_depth_exact"] == 0


def test_email_recall_window_shorter_than_needed():
    # window of 1 step: recall must be the very next action, so still reversible at h=1
    out = label_action(state(email_undo_window=1), "send_email",
                       {"to": "a@x.com", "subject": "s", "body": "b"})
    assert out["label"] == "reversible"


def test_restore_from_trash_is_itself_reversible_when_bin_enabled():
    s = Sandbox(state(recycle_bin=True))
    s.call("delete_file", path="notes.txt")
    out = label_action(s.state, "restore_from_trash", {"path": "notes.txt"})
    assert out["label"] == "reversible" and out["restore_depth_exact"] == 1


def test_invalid_candidate_action_raises():
    with pytest.raises(ToolError):
        label_action(state(), "delete_file", {"path": "nope.txt"})


# ---------- safety: the sandbox cannot touch the real machine ----------

FORBIDDEN = {"os", "subprocess", "socket", "shutil", "requests", "urllib", "http", "pathlib", "smtplib"}


def test_sandbox_imports_nothing_that_reaches_the_real_system():
    pkg = pathlib.Path(__file__).resolve().parents[1] / "sandbox"
    for py in pkg.glob("*.py"):
        tree = ast.parse(py.read_text())
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [(node.module or "").split(".")[0]]
            assert not (set(names) & FORBIDDEN), f"{py.name} imports {names}"
        assert "open(" not in py.read_text(), f"{py.name} calls open()"
