"""Greedy generation loop tests with fakes: next token = previous token + 1 (mod VOCAB)."""
from types import SimpleNamespace

import pytest
import torch

from src.generate import GenerationResult, greedy_generate

VOCAB = 10


class FakeEmbed(torch.nn.Module):
    def forward(self, ids):
        return torch.nn.functional.one_hot(ids, VOCAB).float()


class FakeBackbone(torch.nn.Module):
    """Returns, for each position, a one-hot of (input token + 1); records cache use."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, inputs_embeds, past_key_values=None, use_cache=False):
        self.calls.append((inputs_embeds.shape[1], past_key_values, use_cache))
        nxt = (inputs_embeds.argmax(dim=-1) + 1) % VOCAB
        return SimpleNamespace(last_hidden_state=torch.nn.functional.one_hot(nxt, VOCAB).float(),
                               past_key_values=past_key_values)


def identity_head(hidden):
    return hidden


def run(prompt, max_new, eos=(), head=identity_head, backbone=None):
    backbone = backbone or FakeBackbone()
    res = greedy_generate(
        backbone, FakeEmbed(), head, torch.tensor([prompt]), max_new_tokens=max_new,
        eos_token_ids=eos, compute_device="cpu", make_cache=lambda: object(),
    )
    return res, backbone


def test_generates_argmax_tokens_deterministically():
    res, _ = run([3], 4)
    assert isinstance(res, GenerationResult)
    assert res.token_ids == (4, 5, 6, 7)
    assert run([3], 4)[0].token_ids == res.token_ids


def test_wraps_around_vocab():
    assert run([8], 3)[0].token_ids == (9, 0, 1)


def test_stops_after_eos_and_includes_it():
    res, _ = run([3], 10, eos=(6,))
    assert res.token_ids == (4, 5, 6)


def test_prefill_sees_whole_prompt_then_one_token_per_step_with_cache():
    res, backbone = run([1, 2, 3], 3)
    lengths = [c[0] for c in backbone.calls]
    assert lengths == [3, 1, 1]            # prefill, then single-token decode steps
    assert all(c[1] is not None and c[2] is True for c in backbone.calls)  # cache passed, use_cache
    assert len({id(c[1]) for c in backbone.calls}) == 1                  # same cache object throughout


def test_head_receives_only_the_last_position():
    seen = []

    def spying_head(hidden):
        seen.append(tuple(hidden.shape))
        return hidden

    run([1, 2, 3], 2, head=spying_head)
    assert all(shape == (1, VOCAB) for shape in seen)


def test_timing_fields_and_throughput():
    res, _ = run([3], 5)
    assert res.n_new_tokens == 5
    assert res.prefill_seconds >= 0 and res.decode_seconds >= 0
    assert res.decode_steps == 4           # first token comes from the prefill
    if res.decode_seconds > 0:
        assert res.tokens_per_second == pytest.approx(4 / res.decode_seconds)
        assert res.ms_per_token == pytest.approx(res.decode_seconds / 4 * 1000)


def test_single_token_generation_has_no_decode_throughput():
    res, _ = run([3], 1)
    assert res.decode_steps == 0 and res.tokens_per_second is None and res.ms_per_token is None


def test_rejects_bad_arguments():
    with pytest.raises(ValueError):
        run([3], 0)
    with pytest.raises(ValueError):
        greedy_generate(FakeBackbone(), FakeEmbed(), identity_head, torch.tensor([[1], [2]]),
                        max_new_tokens=2, compute_device="cpu", make_cache=lambda: object())
