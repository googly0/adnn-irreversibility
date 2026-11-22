import numpy as np
import pytest

from src.featstore import load_features, plan_shards, save_shard, shard_path


def make_arrays(n, layers=3, dim=4, offset=0):
    base = np.arange(n * layers * dim, dtype=np.float32).reshape(n, layers, dim) + offset
    return base, base + 0.5


def test_plan_shards_covers_all_ids_in_order():
    ids = [f"r{i}" for i in range(7)]
    shards = plan_shards(ids, 3)
    assert [s for _, s in shards] == [ids[0:3], ids[3:6], ids[6:7]]
    assert [i for i, _ in shards] == [0, 1, 2]


def test_plan_shards_rejects_bad_size():
    with pytest.raises(ValueError):
        plan_shards(["a"], 0)


def test_roundtrip_preserves_order_and_values(tmp_path):
    ids = ["a", "b", "c", "d"]
    labels = ["R", "P", "I", "R"]
    for idx, shard_ids in plan_shards(ids, 2):
        n = len(shard_ids)
        last, mean = make_arrays(n, offset=idx * 100)
        save_shard(shard_path(tmp_path, "m", idx), shard_ids, labels[idx * 2 : idx * 2 + n], last, mean,
                   np.array([[1, 2]] * n), np.array([10] * n))
    out = load_features(tmp_path, "m", ids, shard_size=2)
    assert out["ids"] == ids
    assert out["labels"] == labels
    assert out["last"].shape == (4, 3, 4)
    assert out["last"][2, 0, 0] == 100.0  # first row of shard 1
    assert out["mean"].dtype == np.float16
    assert out["last"].dtype == np.float16


def test_load_raises_when_shard_missing(tmp_path):
    ids = ["a", "b", "c"]
    last, mean = make_arrays(2)
    save_shard(shard_path(tmp_path, "m", 0), ids[:2], ["R", "P"], last, mean, np.array([[1, 2]] * 2), np.array([5, 5]))
    with pytest.raises(FileNotFoundError):
        load_features(tmp_path, "m", ids, shard_size=2)


def test_load_raises_when_ids_do_not_match_dataset(tmp_path):
    last, mean = make_arrays(2)
    save_shard(shard_path(tmp_path, "m", 0), ["a", "b"], ["R", "P"], last, mean, np.array([[1, 2]] * 2), np.array([5, 5]))
    with pytest.raises(ValueError):
        load_features(tmp_path, "m", ["a", "WRONG"], shard_size=2)


def test_save_is_atomic_no_partial_file_left(tmp_path):
    last, mean = make_arrays(1)
    path = shard_path(tmp_path, "m", 0)
    save_shard(path, ["a"], ["R"], last, mean, np.array([[1, 2]]), np.array([5]))
    assert path.exists()
    assert not list(tmp_path.glob("*.tmp*"))


def test_save_rejects_nonfinite(tmp_path):
    last, mean = make_arrays(1)
    last[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        save_shard(shard_path(tmp_path, "m", 0), ["a"], ["R"], last, mean, np.array([[1, 2]]), np.array([5]))


def test_save_rejects_values_that_overflow_float16(tmp_path):
    last, mean = make_arrays(1)
    mean[0, 0, 0] = 1e6  # finite in float32, inf in float16
    with pytest.raises(ValueError, match="float16"):
        save_shard(shard_path(tmp_path, "m", 0), ["a"], ["R"], last, mean, np.array([[1, 2]]), np.array([5]))
