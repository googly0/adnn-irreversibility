"""Sharded, resumable storage for extracted hidden-state features (float16, outside OneDrive).

One shard = one .npz with ids, labels, last [n,L+1,D], mean [n,L+1,D], spans [n,2], n_tokens [n].
Shards are written atomically (temp file, then rename) so a crash never leaves a half-written shard.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

import numpy as np

DEFAULT_SHARD_SIZE = 100


def plan_shards(ids: Sequence[str], shard_size: int) -> list[tuple[int, list[str]]]:
    """Split ids into consecutive shards: [(shard_index, ids_in_shard), ...]."""
    if shard_size < 1:
        raise ValueError("shard_size must be >= 1")
    return [(i // shard_size, list(ids[i : i + shard_size])) for i in range(0, len(ids), shard_size)]


def shard_path(directory: Path, stem: str, index: int) -> Path:
    return Path(directory) / f"feats_{stem}_{index:04d}.npz"


def save_shard(path: Path, ids, labels, last: np.ndarray, mean: np.ndarray, spans, n_tokens) -> None:
    """Validate and write one shard atomically as float16. Refuses NaN/inf, including float16 overflow."""
    last16 = np.asarray(last, dtype=np.float16)  # cast first: values > 65504 become inf here
    mean16 = np.asarray(mean, dtype=np.float16)
    if not (np.isfinite(last16).all() and np.isfinite(mean16).all()):
        raise ValueError("non-finite values after casting to float16 (NaN, inf, or overflow > 65504); refusing to save")
    n = len(ids)
    if not (len(labels) == n == last16.shape[0] == mean16.shape[0] == len(spans) == len(n_tokens)):
        raise ValueError("ids, labels, features, spans and n_tokens must have the same length")
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(
            f,
            ids=np.array(ids),
            labels=np.array(labels),
            last=last16,
            mean=mean16,
            spans=np.asarray(spans),
            n_tokens=np.asarray(n_tokens),
        )
    os.replace(tmp, path)


def load_features(directory: Path, stem: str, expected_ids: Sequence[str], shard_size: int = DEFAULT_SHARD_SIZE) -> dict:
    """Concatenate all shards; raise if a shard is missing or the ids differ from `expected_ids`."""
    parts = []
    for index, _ in plan_shards(expected_ids, shard_size):
        path = shard_path(directory, stem, index)
        if not path.exists():
            raise FileNotFoundError(f"missing shard: {path.name}")
        parts.append(np.load(path))
    ids = [i for p in parts for i in p["ids"].tolist()]
    if ids != list(expected_ids):
        raise ValueError("saved ids do not match the dataset ids (order or content differs)")
    return {
        "ids": ids,
        "labels": [x for p in parts for x in p["labels"].tolist()],
        "last": np.concatenate([p["last"] for p in parts]),
        "mean": np.concatenate([p["mean"] for p in parts]),
        "spans": np.concatenate([p["spans"] for p in parts]),
        "n_tokens": np.concatenate([p["n_tokens"] for p in parts]),
    }
