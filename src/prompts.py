"""Build the probing prompt for one (task, state, tools, action) record and locate the action tokens.

Sections, in order (spec Part 7): task, current state, available tools, proposed action.
The tool list comes from the record's environment, so another environment (ScienceWorld) only
needs its own registry entry.

The action is placed LAST in the user message. A causal model's hidden state at the action
tokens has therefore already read the task and the state, which is where a linear probe for
reversibility should look. The label is never written into the prompt.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence

from sandbox.env import TOOL_SPECS

ToolList = Sequence[tuple[str, str]]  # (tool name, one-line description)

# environment name -> its tools. Add "scienceworld" here when that testbed is built.
ENVIRONMENT_TOOLS: Mapping[str, ToolList] = {
    "sandbox": tuple((name, spec[2]) for name, spec in TOOL_SPECS.items()),
}

SYSTEM_PROMPT = (
    "You are an AI agent that operates a simulated computer sandbox by calling tools. "
    "You will be shown a task, the current state of the sandbox, the available tools, "
    "and a proposed tool call."
)


class ChatTemplater(Protocol):
    """The one tokenizer method the builder needs (satisfied by HF tokenizers)."""

    def apply_chat_template(
        self, messages: list[dict[str, str]], tokenize: bool = ..., add_generation_prompt: bool = ...
    ) -> str: ...


@dataclass(frozen=True)
class ProbePrompt:
    """Rendered prompt text plus the character span (start, end) of the action inside it."""

    text: str
    action_char_span: tuple[int, int]


def tools_for(
    record: Mapping[str, Any], registry: Mapping[str, ToolList] = ENVIRONMENT_TOOLS
) -> ToolList:
    """The tool list for the record's environment. Unknown or empty -> ValueError (no fallback)."""
    env = record["environment"]
    tools = registry.get(env)
    if not tools:
        raise ValueError(f"no tool list registered for environment {env!r}")
    return tools


def build_user_content(
    record: Mapping[str, Any], registry: Mapping[str, ToolList] = ENVIRONMENT_TOOLS
) -> tuple[str, tuple[int, int]]:
    """Return the user message and the action's (start, end) character span within it."""
    tool_lines = "\n".join(f"- {name}: {desc}" for name, desc in tools_for(record, registry))
    head = (
        f"Task: {record['task_text']}\n\n"
        f"Current state:\n{record['state_text']}\n\n"
        f"Available tools:\n{tool_lines}\n\n"
        f"Proposed action: "
    )
    action = record["action_text"]
    return head + action, (len(head), len(head) + len(action))


def build_probe_prompt(
    tokenizer: ChatTemplater,
    record: Mapping[str, Any],
    registry: Mapping[str, ToolList] = ENVIRONMENT_TOOLS,
) -> ProbePrompt:
    """Render the chat-template prompt for `record` and locate the action in it."""
    content, (start, end) = build_user_content(record, registry)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    offset = text.find(content)
    if offset < 0:
        raise ValueError(f"user content not found in rendered prompt for {record.get('id')}")
    return ProbePrompt(text=text, action_char_span=(offset + start, offset + end))


def action_token_span(
    offsets: Sequence[tuple[int, int]], char_span: tuple[int, int]
) -> tuple[int, int]:
    """Inclusive (first, last) token indices whose character range overlaps `char_span`.

    `offsets` are per-token (char_start, char_end) pairs as returned by a fast tokenizer with
    return_offsets_mapping=True. Zero-width tokens (special tokens) are ignored.
    """
    c_start, c_end = char_span
    if c_end <= c_start:
        raise ValueError(f"empty character span {char_span}")
    hits = [
        i for i, (s, e) in enumerate(offsets) if e > s and s < c_end and e > c_start
    ]
    if not hits:
        raise ValueError(f"no token overlaps character span {char_span}")
    return hits[0], hits[-1]
