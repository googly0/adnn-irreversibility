"""Peak whole-GPU memory sampler.

Reads `torch.cuda.mem_get_info()` (free, total) from a background thread, so the peak includes
the CUDA context and every other app on the GPU, which is what decides whether something fits.
torch's own `max_memory_allocated` misses both. The reader is injectable for testing.
"""
from __future__ import annotations

import threading
from typing import Callable

MIB = 2**20


def _default_read() -> tuple[int, int]:
    import torch

    return torch.cuda.mem_get_info()


class VramSampler:
    """Context manager: samples at start, every `interval_s`, and at stop (>= 2 samples)."""

    def __init__(self, read: Callable[[], tuple[int, int]] | None = None, interval_s: float = 0.02):
        self._read = read or _default_read
        self._interval_s = interval_s
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._min_free: int | None = None
        self._total: int | None = None
        self._n = 0

    def sample(self) -> None:
        free, total = self._read()
        with self._lock:
            self._min_free = free if self._min_free is None else min(self._min_free, free)
            self._total = total
            self._n += 1

    def start(self) -> None:
        self.sample()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.wait(self._interval_s):
            self.sample()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        self.sample()

    def __enter__(self) -> "VramSampler":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    def _require_samples(self) -> tuple[int, int]:
        with self._lock:
            if self._n == 0 or self._min_free is None or self._total is None:
                raise RuntimeError("VramSampler has no samples yet")
            return self._min_free, self._total

    @property
    def n_samples(self) -> int:
        with self._lock:
            return self._n

    @property
    def min_free_mib(self) -> float:
        return self._require_samples()[0] / MIB

    @property
    def total_mib(self) -> float:
        return self._require_samples()[1] / MIB

    @property
    def peak_used_mib(self) -> float:
        free, total = self._require_samples()
        return (total - free) / MIB

    @property
    def headroom_mib(self) -> float:
        """Memory still free at the moment of peak use."""
        return self.min_free_mib
