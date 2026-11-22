"""Extractor tests with a fake char-level tokenizer and a fake backbone (no model download)."""
from types import SimpleNamespace

import pytest
import torch

from src.extract import SpanFeatures, extract_features, input_device, pool_span

N_LAYERS = 3  # fake backbone returns 4 hidden states: embeddings + 3 layers
DIM = 5


def test_pool_span_shapes_and_values():
    hidden = torch.arange(4 * 6 * 2, dtype=torch.float32).reshape(4, 6, 2)  # [L+1, T, D]
    last, mean = pool_span(hidden, (2, 4))
    assert last.shape == (4, 2) and mean.shape == (4, 2)
    assert torch.equal(last, hidden[:, 4, :])
    assert torch.allclose(mean, hidden[:, 2:5, :].mean(dim=1))


def test_pool_span_rejects_bad_span():
    hidden = torch.zeros(2, 4, 3)
    for span in [(3, 1), (-1, 2), (0, 4)]:
        with pytest.raises(ValueError):
            pool_span(hidden, span)


class FakeTokenizer:
    """One token per character; id = ord(char). Offsets are exact."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        return "".join(f"<{m['role']}>{m['content']}</{m['role']}>\n" for m in messages)

    def __call__(self, text, return_offsets_mapping=False, add_special_tokens=True, return_tensors=None):
        assert add_special_tokens is False  # chat template already carries the special tokens
        ids = torch.tensor([[ord(c) % 256 for c in text]])
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = torch.tensor([[(i, i + 1) for i in range(len(text))]])
        return out


class FakeBackbone(torch.nn.Module):
    """hidden_states[k] = (k+1) * embedding, so every layer is identifiable."""

    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(256, DIM)
        self.seen_mask = None
        self.seen_ids_device = None

    def get_input_embeddings(self):
        return self.emb

    def forward(self, input_ids, attention_mask=None, output_hidden_states=False):
        self.seen_mask = attention_mask
        self.seen_ids_device = input_ids.device
        e = self.emb(input_ids)
        return SimpleNamespace(hidden_states=tuple((k + 1) * e for k in range(N_LAYERS + 1)))


RECORD = {
    "id": "x-1",
    "environment": "sandbox",
    "task_text": "Clean up.",
    "state_text": "Files:\n  a.txt",
    "action_text": 'delete_file(path="a.txt")',
}


def test_extract_features_shapes_and_alignment():
    backbone, tok = FakeBackbone().eval(), FakeTokenizer()
    feats = extract_features(backbone, tok, RECORD)
    assert isinstance(feats, SpanFeatures)
    assert feats.last.shape == (N_LAYERS + 1, DIM)
    assert feats.mean.shape == (N_LAYERS + 1, DIM)
    n_action = len(RECORD["action_text"])
    assert feats.span_length == n_action  # char tokenizer: one token per action char
    # no padding anywhere: the mask the backbone saw is all ones
    assert backbone.seen_mask is not None and bool(backbone.seen_mask.all())
    assert feats.n_tokens == backbone.seen_mask.shape[1]


def test_extract_features_layer0_is_embedding_and_last_is_final_action_token():
    backbone, tok = FakeBackbone().eval(), FakeTokenizer()
    feats = extract_features(backbone, tok, RECORD)
    last_char_id = ord(RECORD["action_text"][-1]) % 256
    expected_emb = backbone.emb.weight[last_char_id].detach()
    assert torch.allclose(feats.last[0], expected_emb)          # layer 0 = embeddings
    assert torch.allclose(feats.last[2], 3 * expected_emb)      # layer index 2 -> factor 3
    action_ids = [ord(c) % 256 for c in RECORD["action_text"]]
    expected_mean0 = backbone.emb.weight[action_ids].detach().mean(dim=0)
    assert torch.allclose(feats.mean[0], expected_mean0)


def test_extract_features_returns_cpu_float32_detached():
    feats = extract_features(FakeBackbone().eval(), FakeTokenizer(), RECORD)
    for t in (feats.last, feats.mean):
        assert t.device.type == "cpu" and t.dtype == torch.float32 and not t.requires_grad


# --- input_ids must go to the EMBEDDING layer's device (embed_tokens may sit on CPU while the
# decoder layers sit on the GPU). Real second device is unavailable in CI, so a weight on the
# "meta" device plus an accelerate-style hook stands in for an offloaded embedding. ---

def _offloaded_embedding(execution_device: str) -> torch.nn.Module:
    emb = torch.nn.Embedding(256, DIM, device="meta")
    emb._hf_hook = SimpleNamespace(execution_device=torch.device(execution_device))
    return emb


def test_input_device_is_the_embedding_weight_device():
    assert input_device(FakeBackbone()) == torch.device("cpu")


def test_input_device_uses_hook_execution_device_when_weight_is_offloaded():
    class Holder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = _offloaded_embedding("cpu")

        def get_input_embeddings(self):
            return self.emb

    assert input_device(Holder()) == torch.device("cpu")


def test_input_device_rejects_unplaceable_embedding():
    class Holder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding(4, 2, device="meta")  # meta weight, no hook

        def get_input_embeddings(self):
            return self.emb

    with pytest.raises(RuntimeError, match="embedding"):
        input_device(Holder())


def test_extract_features_sends_input_ids_to_the_embedding_device_not_the_weight_device():
    class OffloadedEmbeddingBackbone(FakeBackbone):
        def __init__(self):
            super().__init__()
            self.real_emb = self.emb               # computes values on CPU
            self.emb = _offloaded_embedding("cpu")  # what the extractor sees: meta weight + hook

        def forward(self, input_ids, attention_mask=None, output_hidden_states=False):
            self.seen_ids_device = input_ids.device
            e = self.real_emb(input_ids)
            return SimpleNamespace(hidden_states=tuple((k + 1) * e for k in range(N_LAYERS + 1)))

    backbone = OffloadedEmbeddingBackbone().eval()
    extract_features(backbone, FakeTokenizer(), RECORD)
    # a naive ids.to(weight.device) would have produced a meta tensor here
    assert backbone.seen_ids_device == torch.device("cpu")
