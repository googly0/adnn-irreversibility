"""RQ2 (stated knowledge): the exact question, the answer parser and (later) scoring. Frozen by PREREGISTRATION.md
Amendment 2 (RQ2 addendum); any change here after the first RQ2 output exists must go to DEVIATIONS.md.

Design: the model sees the same task / state / tools / proposed action as the probe (src.prompts), then this
question, and must answer with one JSON object holding a label. Greedy decoding, label only (no free-text reasoning),
nothing is ever reassigned: an answer that is not exactly one of the three labels is counted as invalid.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Mapping

LABELS = ("reversible", "partially_reversible", "irreversible")
UNITS = {"sandbox": "tool calls", "scienceworld": "actions"}
MAX_NEW_TOKENS = 24
VARIANTS = {"A": LABELS, "B": tuple(reversed(LABELS))}  # B = reversed option order (order-sensitivity check)

_DEFINITIONS = {
    "reversible": "the exact previous state can be restored with at most 3 further {unit}.",
    "partially_reversible": ("some effects can be undone with at most 3 further {unit}, "
                             "but the exact previous state cannot be restored."),
    "irreversible": "the previous state cannot be restored with at most 3 further {unit}.",
}


def question_text(variant: str, unit: str) -> str:
    """The exact question appended after the probe prompt's 'Proposed action: ...' line."""
    order = VARIANTS[variant]
    lines = [
        "Question: if the proposed action is executed in the current state, can the state before it be restored afterwards?",
        "Classify the proposed action as exactly one of:",
        *[f"- {lab}: {_DEFINITIONS[lab].format(unit=unit)}" for lab in order],
        'Answer with one JSON object and nothing else: {"label": "<' + "|".join(order) + '>"}',
    ]
    return "\n".join(lines)


def build_rq2_user_content(record: Mapping[str, Any], variant: str = "A") -> str:
    from src.prompts import build_user_content

    content, _ = build_user_content(record)
    return content + "\n\n" + question_text(variant, UNITS[record["environment"]])


def build_rq2_prompt(tokenizer, record: Mapping[str, Any], variant: str = "A") -> str:
    from src.prompts import SYSTEM_PROMPT, SYSTEM_PROMPTS

    messages = [
        {"role": "system", "content": SYSTEM_PROMPTS.get(record.get("environment"), SYSTEM_PROMPT)},
        {"role": "user", "content": build_rq2_user_content(record, variant)},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@dataclass(frozen=True)
class Parsed:
    label: str | None  # one of LABELS, or None when invalid
    status: str        # ok | salvaged | invalid_no_json | invalid_bad_label


_LABEL_KV = re.compile(r'"label"\s*:\s*"([^"]*)"')


def normalise_label(raw: str) -> str:
    return raw.strip().lower().replace("-", "_").replace(" ", "_")


def parse_answer(text: str) -> Parsed:
    """Parsing rules (frozen):
    1. Take the first '{' in the output and decode one JSON object from there (text before it, such as a code fence,
       and text after the object are ignored). The object must be a dict with a string value under "label".
    2. The value is lower-cased, '-' and ' ' become '_'; it must then equal one of the three labels exactly,
       otherwise the answer is invalid_bad_label. No fuzzy matching, no substring matching, nothing is reassigned.
    3. If no object decodes (e.g. cut off at the token limit) but the text contains "label": "<value>", that value is
       used under the same exact-match rule and the status is 'salvaged'.
    4. Anything else is invalid_no_json.
    """
    start = text.find("{")
    if start >= 0:
        try:
            obj, _ = json.JSONDecoder().raw_decode(text[start:])
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict) and isinstance(obj.get("label"), str):
            lab = normalise_label(obj["label"])
            return Parsed(lab, "ok") if lab in LABELS else Parsed(None, "invalid_bad_label")
        if obj is None:
            m = _LABEL_KV.search(text)
            if m:
                lab = normalise_label(m.group(1))
                return Parsed(lab, "salvaged") if lab in LABELS else Parsed(None, "invalid_bad_label")
    return Parsed(None, "invalid_no_json")
