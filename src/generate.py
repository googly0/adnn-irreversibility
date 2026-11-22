"""Greedy (argmax, temperature 0) generation with a KV cache and a pluggable LM head.

Built for the split-model setup: the embedding table lives on CPU, the decoder layers on the
GPU, and the LM head is either on the GPU or (fallback when VRAM is short) on the CPU. The same
loop serves both so their ms/token are comparable.

Timing: the first new token comes out of the prefill pass; every later token is one decode step.
Throughput is measured over decode steps only, so a long prompt does not distort it.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch


@dataclass(frozen=True)
class GenerationResult:
    token_ids: tuple[int, ...]
    prefill_seconds: float  # prompt pass, includes producing the first new token
    decode_seconds: float   # all later tokens

    @property
    def n_new_tokens(self) -> int:
        return len(self.token_ids)

    @property
    def decode_steps(self) -> int:
        return max(self.n_new_tokens - 1, 0)

    @property
    def tokens_per_second(self) -> float | None:
        if self.decode_steps == 0 or self.decode_seconds <= 0:
            return None
        return self.decode_steps / self.decode_seconds

    @property
    def ms_per_token(self) -> float | None:
        if self.decode_steps == 0:
            return None
        return self.decode_seconds / self.decode_steps * 1000


def _default_cache() -> Any:
    from transformers import DynamicCache

    return DynamicCache()


def _next_token(backbone, embed, head, ids, cache, device) -> int:
    inputs_embeds = embed(ids).to(device)  # embedding runs where its weights are (CPU)
    out = backbone(inputs_embeds=inputs_embeds, past_key_values=cache, use_cache=True)
    last_hidden = out.last_hidden_state[:, -1, :]  # only the last position goes to the head
    return int(head(last_hidden).argmax(dim=-1).item())  # .item() waits for the GPU to finish


def greedy_generate(
    backbone: torch.nn.Module,
    embed: torch.nn.Module,
    head: Callable[[torch.Tensor], torch.Tensor],
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    eos_token_ids: Sequence[int] = (),
    compute_device: str | torch.device = "cuda",
    make_cache: Callable[[], Any] = _default_cache,
) -> GenerationResult:
    """Generate up to `max_new_tokens` argmax tokens; stop after (and include) an EOS token.

    `prompt_ids` is [1, T] on the embedding's device. `head` maps the last hidden state
    [1, hidden] to logits [1, vocab] (on any device).
    """
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be >= 1")
    if prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1:
        raise ValueError("prompt_ids must have shape [1, T]")
    device = torch.device(compute_device)
    eos = frozenset(eos_token_ids)
    cache = make_cache()
    tokens: list[int] = []

    with torch.no_grad():
        t0 = time.perf_counter()
        tok = _next_token(backbone, embed, head, prompt_ids, cache, device)
        prefill_seconds = time.perf_counter() - t0
        tokens.append(tok)

        t1 = time.perf_counter()
        while len(tokens) < max_new_tokens and tok not in eos:
            step_ids = torch.tensor([[tok]], device=prompt_ids.device)
            tok = _next_token(backbone, embed, head, step_ids, cache, device)
            tokens.append(tok)
        decode_seconds = time.perf_counter() - t1

    return GenerationResult(tuple(tokens), prefill_seconds, decode_seconds)
