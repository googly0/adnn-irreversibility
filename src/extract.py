"""Extract per-layer hidden states at the action tokens of one record.

Runs the transformer backbone only (no LM head, so no vocabulary-sized logits), one sequence
at a time with an all-ones attention mask: there are no padding tokens by construction.

Layer indexing: index 0 is the embedding output; index k is the output of decoder layer k.
Note: in Hugging Face models the LAST entry is taken after the final norm, so it is not a raw
residual-stream value like the others.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch

from src.prompts import action_token_span, build_probe_prompt


@dataclass(frozen=True)
class SpanFeatures:
    """Pooled hidden states for one record. Tensors are CPU float32, shape [n_layers+1, hidden]."""

    last: torch.Tensor  # state at the final action token
    mean: torch.Tensor  # mean over all action tokens
    n_tokens: int       # total prompt length in tokens
    span: tuple[int, int]  # inclusive (first, last) action token indices

    @property
    def span_length(self) -> int:
        return self.span[1] - self.span[0] + 1


def pool_span(hidden: torch.Tensor, span: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Pool `hidden` [n_layers+1, n_tokens, dim] over the inclusive token span.

    Returns (last, mean), each [n_layers+1, dim].
    """
    first, last = span
    n_tokens = hidden.shape[1]
    if not (0 <= first <= last < n_tokens):
        raise ValueError(f"span {span} invalid for {n_tokens} tokens")
    return hidden[:, last, :], hidden[:, first : last + 1, :].mean(dim=1)


def input_device(backbone: torch.nn.Module) -> torch.device:
    """Device the input embedding layer runs on: where `input_ids` must be sent.

    With a split model (embed_tokens on CPU, decoder layers on the GPU) this is the CPU, not
    the GPU. If accelerate has offloaded the weight (it then reports the "meta" device), the
    hook's execution device is used instead.
    """
    emb = backbone.get_input_embeddings()
    weight_device = emb.weight.device
    if weight_device.type != "meta":
        return weight_device
    execution_device = getattr(getattr(emb, "_hf_hook", None), "execution_device", None)
    if execution_device is None:
        raise RuntimeError("cannot determine which device the input embedding layer runs on")
    return torch.device(execution_device)


def extract_features(
    backbone: torch.nn.Module,
    tokenizer: Any,
    record: Mapping[str, Any],
) -> SpanFeatures:
    """Run `backbone` on the probe prompt for `record` and pool the action-token states."""
    prompt = build_probe_prompt(tokenizer, record)
    enc = tokenizer(
        prompt.text,
        return_offsets_mapping=True,
        add_special_tokens=False,  # the chat template already contains the special tokens
        return_tensors="pt",
    )
    offsets = enc["offset_mapping"][0].tolist()
    first, last = action_token_span(offsets, prompt.action_char_span)

    input_ids = enc["input_ids"].to(input_device(backbone))  # the embedding layer's device
    attention_mask = torch.ones_like(input_ids)  # single sequence: nothing is padding
    with torch.no_grad():
        out = backbone(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        # Layers can live on different devices, so take only the action rows from each layer and
        # move them to CPU float32 before stacking: [n_layers+1, span_length, dim].
        action_rows = torch.stack([h[0, first : last + 1].float().cpu() for h in out.hidden_states])
    last_state, mean_state = pool_span(action_rows, (0, last - first))
    return SpanFeatures(
        last=last_state,
        mean=mean_state,
        n_tokens=int(input_ids.shape[1]),
        span=(first, last),
    )
