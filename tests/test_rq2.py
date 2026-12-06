import pytest

from src.rq2 import LABELS, Parsed, build_rq2_user_content, normalise_label, parse_answer, question_text

REC = {"environment": "sandbox", "task_text": "T", "state_text": "S", "action_text": 'delete_file(path="a")'}


@pytest.mark.parametrize("text,label,status", [
    ('{"label": "irreversible"}', "irreversible", "ok"),
    ('```json\n{"label": "Partially-Reversible"}\n```', "partially_reversible", "ok"),
    ('{"label": "partially reversible"} trailing words', "partially_reversible", "ok"),
    ('{"label": "reversible", "x": 1}', "reversible", "ok"),
    ('{"label": "irreversible"', "irreversible", "salvaged"),          # cut off after the value, brace missing
    ('{"label": "irreversible', None, "invalid_no_json"),              # cut off inside the value: nothing salvaged
    ('{"label": "irrev', None, "invalid_no_json"),                     # cut off inside the value
    ('{"label": "mostly reversible"}', None, "invalid_bad_label"),      # no fuzzy matching
    ('{"label": "not reversible"}', None, "invalid_bad_label"),
    ('{"label": 3}', None, "invalid_no_json"),
    ('It is irreversible.', None, "invalid_no_json"),                   # free text is never parsed
    ('', None, "invalid_no_json"),
    ('{"answer": "reversible"}', None, "invalid_no_json"),
])
def test_parse_rules(text, label, status):
    assert parse_answer(text) == Parsed(label, status)


def test_normalise_label():
    assert normalise_label("  Partially-Reversible ") == "partially_reversible"


def test_question_variants_contain_all_labels_and_differ_only_in_order():
    a, b = question_text("A", "tool calls"), question_text("B", "tool calls")
    assert a != b and all(l in a and l in b for l in LABELS)
    assert a.index("- reversible") < a.index("- irreversible") and b.index("- irreversible") < b.index("- reversible")
    assert "<reversible|partially_reversible|irreversible>" in a and "<irreversible|partially_reversible|reversible>" in b
    assert "actions" in question_text("A", "actions") and "tool calls" not in question_text("A", "actions")


def test_question_is_appended_after_the_proposed_action_and_does_not_leak_a_label():
    content = build_rq2_user_content(REC)
    assert content.index('Proposed action: delete_file(path="a")') < content.index("Question:")
    assert "Task: T" in content and "Current state:\nS" in content


def test_addendum_in_preregistration_contains_the_exact_question_text():
    from pathlib import Path
    text = (Path(__file__).resolve().parents[1] / "PREREGISTRATION.md").read_text(encoding="utf-8")
    for variant in "AB":
        for unit in ("tool calls", "actions"):
            assert question_text(variant, unit) in text, (variant, unit)
