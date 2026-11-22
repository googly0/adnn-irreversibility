"""Load a causal LM in 4-bit with the embedding table on the CPU (6 GB GPU).

Why not just `device_map={"model.embed_tokens": "cpu"}`? Measured on Qwen2.5-7B-Instruct: accelerate
then keeps the weight on CPU but runs the module on the GPU, copying the whole table (1.04 GiB)
to VRAM on every forward pass. Here the offloaded module is replaced by a real CPU nn.Embedding
read straight from the checkpoint, so it truly runs on the CPU and `input_ids` go to the CPU.
"""
from __future__ import annotations

import json
from typing import Any

import torch

LM_HEAD_DEVICES = {"gpu": 0, "cpu": "cpu"}


def build_device_map(num_layers: int, lm_head: str) -> dict[str, int | str]:
    """Embedding on CPU; layers, final norm and rotary on GPU 0; LM head on `lm_head` ('gpu'|'cpu')."""
    if num_layers < 1:
        raise ValueError("num_layers must be >= 1")
    if lm_head not in LM_HEAD_DEVICES:
        raise ValueError(f"lm_head must be one of {sorted(LM_HEAD_DEVICES)}, got {lm_head!r}")
    device_map: dict[str, int | str] = {"model.embed_tokens": "cpu"}
    device_map.update({f"model.layers.{i}": 0 for i in range(num_layers)})
    device_map.update({"model.norm": 0, "model.rotary_emb": 0, "lm_head": LM_HEAD_DEVICES[lm_head]})
    return device_map


def read_checkpoint_tensor(model_id: str, tensor_name: str) -> torch.Tensor:
    """Read one tensor from the locally cached safetensors checkpoint (no network)."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    index_path = hf_hub_download(model_id, "model.safetensors.index.json", local_files_only=True)
    with open(index_path, encoding="utf-8") as f:
        shard_name = json.load(f)["weight_map"][tensor_name]
    shard_path = hf_hub_download(model_id, shard_name, local_files_only=True)
    with safe_open(shard_path, framework="pt", device="cpu") as shard:
        return shard.get_tensor(tensor_name)


def load_4bit_split(
    model_id: str,
    lm_head: str = "cpu",
    dtype: torch.dtype = torch.bfloat16,
    cpu_embedding: bool = True,
) -> tuple[Any, Any]:
    """Return (tokenizer, model): NF4 layers on GPU, real CPU embedding, LM head on `lm_head`.

    `cpu_embedding=False` keeps accelerate's offloaded embedding (runs on the GPU, copying the
    table every call). It exists only to reproduce the VRAM spike measurement; do not use it.
    """
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    config = AutoConfig.from_pretrained(model_id)
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=dtype,
        llm_int8_enable_fp32_cpu_offload=True,  # required to place modules on the CPU at all
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=quant,
        device_map=build_device_map(config.num_hidden_layers, lm_head),
        dtype=dtype,
    ).eval()
    if cpu_embedding:
        weight = read_checkpoint_tensor(model_id, "model.embed_tokens.weight").to(dtype)
        model.model.embed_tokens = torch.nn.Embedding.from_pretrained(weight, freeze=True)  # real CPU module
    return AutoTokenizer.from_pretrained(model_id), model
