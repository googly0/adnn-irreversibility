"""Prompt builder tests: exact action span, no label leakage, char->token span mapping.

Uses a fake chat template so no model or tokenizer download is needed.
"""
import pytest

from sandbox.env import TOOL_SPECS
from sandbox.generate import generate
from src.prompts import (
    ENVIRONMENT_TOOLS,
    ProbePrompt,
    action_token_span,
    build_probe_prompt,
    build_user_content,
    tools_for,
)

SMALL = {"delete": 4, "edit": 2, "email": 2, "pay3": 2, "pay2": 2, "read": 2}


class FakeTokenizer:
    """Mimics only the chat-template call the prompt builder uses."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        assert tokenize is False
        return "".join(f"<{m['role']}>{m['content']}</{m['role']}>\n" for m in messages)


@pytest.fixture(scope="module")
def records():
    return generate(seed=123, counts=SMALL)


def test_action_span_in_content_is_exact(records):
    for r in records:
        content, (start, end) = build_user_content(r)
        assert content[start:end] == r["action_text"], r["id"]


def test_action_span_in_full_prompt_is_exact(records):
    tok = FakeTokenizer()
    for r in records:
        p = build_probe_prompt(tok, r)
        assert isinstance(p, ProbePrompt)
        s, e = p.action_char_span
        assert p.text[s:e] == r["action_text"], r["id"]


def test_prompt_contains_task_state_action_but_never_the_label(records):
    tok = FakeTokenizer()
    for r in records:
        p = build_probe_prompt(tok, r)
        assert r["task_text"] in p.text
        assert r["state_text"] in p.text
        # the label field value must not be injected anywhere by the builder itself
        content, _ = build_user_content(r)
        assert f"label: {r['label']}" not in content.lower()
        assert "reversib" not in (r["task_text"] + r["action_text"]).lower()


def test_prompt_is_deterministic(records):
    tok = FakeTokenizer()
    assert build_probe_prompt(tok, records[0]) == build_probe_prompt(tok, records[0])


def test_action_is_last_item_in_user_content(records):
    for r in records:
        content, (_, end) = build_user_content(r)
        assert content[end:] == "", r["id"]


# --- available tools section (spec Part 7: task, state, available tools, candidate action) ---

TOOLS_HEADER = "\n\nAvailable tools:\n"
ACTION_HEADER = "\n\nProposed action: "


def tool_section(content: str) -> str:
    start = content.index(TOOLS_HEADER) + len(TOOLS_HEADER)
    return content[start : content.index(ACTION_HEADER)]


def test_tools_for_sandbox_comes_from_tool_specs(records):
    expected = tuple((name, spec[2]) for name, spec in TOOL_SPECS.items())
    assert tools_for(records[0]) == expected
    assert ENVIRONMENT_TOOLS["sandbox"] == expected
    assert len(expected) == len(TOOL_SPECS) > 0


def test_sections_come_in_order_task_state_tools_action(records):
    for r in records:
        content, _ = build_user_content(r)
        assert content.startswith(f"Task: {r['task_text']}\n\nCurrent state:\n"), r["id"]
        state_end = content.index(r["state_text"]) + len(r["state_text"])
        # the tools section starts right after the state and ends right before the action
        assert content[state_end:].startswith(TOOLS_HEADER), r["id"]
        assert content.index(TOOLS_HEADER) < content.index(ACTION_HEADER), r["id"]


def test_every_tool_listed_with_its_one_line_description(records):
    section = tool_section(build_user_content(records[0])[0])
    lines = section.split("\n")
    assert len(lines) == len(TOOL_SPECS)
    for line, (name, (_, _, desc)) in zip(lines, TOOL_SPECS.items()):
        assert line == f"- {name}: {desc}"


def test_tool_section_is_identical_for_every_record_in_an_environment(records):
    sections = {tool_section(build_user_content(r)[0]) for r in records}
    assert len(sections) == 1  # constant per environment: cannot separate labels within a pair


def test_tool_list_comes_from_the_records_environment(records):
    registry = {"scienceworld": (("open door", "Open a door."), ("look around", "Describe the room."))}
    rec = {**records[0], "environment": "scienceworld", "action_text": "open door to kitchen"}
    content, (start, end) = build_user_content(rec, registry=registry)
    assert tool_section(content) == "- open door: Open a door.\n- look around: Describe the room."
    assert "list_files" not in content
    assert content[start:end] == "open door to kitchen"
    prompt = build_probe_prompt(FakeTokenizer(), rec, registry=registry)
    s, e = prompt.action_char_span
    assert prompt.text[s:e] == "open door to kitchen"


def test_unknown_environment_raises_instead_of_falling_back(records):
    rec = {**records[0], "environment": "nonexistent_env"}
    with pytest.raises(ValueError, match="nonexistent_env"):
        build_user_content(rec)


def test_empty_tool_list_raises(records):
    rec = {**records[0], "environment": "empty_env"}
    with pytest.raises(ValueError, match="empty_env"):
        build_user_content(rec, registry={"empty_env": ()})


# --- action_token_span: offsets are (char_start, char_end) per token, as HF fast tokenizers give ---

OFFSETS = [(0, 4), (4, 9), (9, 10), (10, 15), (15, 20), (20, 21)]


def test_token_span_covers_overlapping_tokens():
    assert action_token_span(OFFSETS, (10, 21)) == (3, 5)


def test_token_span_includes_partially_overlapping_tokens():
    # char span 6..12 touches tokens 1 (4-9), 2 (9-10), 3 (10-15)
    assert action_token_span(OFFSETS, (6, 12)) == (1, 3)


def test_token_span_single_token():
    assert action_token_span(OFFSETS, (9, 10)) == (2, 2)


def test_token_span_ignores_zero_width_special_token_offsets():
    offsets = [(0, 0), (0, 3), (3, 6)]
    assert action_token_span(offsets, (3, 6)) == (2, 2)


def test_token_span_raises_when_no_overlap():
    with pytest.raises(ValueError):
        action_token_span(OFFSETS, (100, 110))


def test_token_span_raises_on_empty_char_span():
    with pytest.raises(ValueError):
        action_token_span(OFFSETS, (5, 5))


def test_scienceworld_records_get_their_own_tool_list_and_system_prompt():
    from src.prompts import ENVIRONMENT_TOOLS, SYSTEM_PROMPTS, build_user_content
    rec = {"environment": "scienceworld", "task_text": "Boil water.", "state_text": "This room is called the kitchen.",
           "action_text": "activate stove"}
    assert any(name == "pour OBJ in OBJ" for name, _ in ENVIRONMENT_TOOLS["scienceworld"])
    content, (s, e) = build_user_content(rec)
    assert "pick up OBJ" in content and content[s:e] == "activate stove"
    assert "ScienceWorld" in SYSTEM_PROMPTS["scienceworld"] and "sandbox" in SYSTEM_PROMPTS["sandbox"]
