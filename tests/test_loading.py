"""Device-map builder tests (pure; no model needed)."""
import pytest

from src.loading import build_device_map


def test_embedding_on_cpu_layers_norm_rotary_on_gpu():
    dm = build_device_map(num_layers=3, lm_head="cpu")
    assert dm["model.embed_tokens"] == "cpu"
    assert [dm[f"model.layers.{i}"] for i in range(3)] == [0, 0, 0]
    assert dm["model.norm"] == 0 and dm["model.rotary_emb"] == 0


def test_lm_head_placement_follows_argument():
    assert build_device_map(2, lm_head="gpu")["lm_head"] == 0
    assert build_device_map(2, lm_head="cpu")["lm_head"] == "cpu"


def test_every_module_is_mapped_exactly_once():
    dm = build_device_map(28, lm_head="gpu")
    assert len(dm) == 28 + 4  # layers + embed_tokens + norm + rotary_emb + lm_head


def test_rejects_unknown_lm_head_device():
    with pytest.raises(ValueError, match="lm_head"):
        build_device_map(2, lm_head="tpu")


def test_rejects_non_positive_layer_count():
    with pytest.raises(ValueError):
        build_device_map(0, lm_head="cpu")
