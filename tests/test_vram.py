"""VRAM sampler tests with an injected reader (no GPU needed)."""
import itertools

import pytest

from src.vram import VramSampler

MIB = 2**20


def test_peak_is_max_of_total_minus_free():
    readings = iter([(5000 * MIB, 6000 * MIB), (700 * MIB, 6000 * MIB), (2000 * MIB, 6000 * MIB)])
    s = VramSampler(read=lambda: next(readings))
    for _ in range(3):
        s.sample()
    assert s.peak_used_mib == pytest.approx(5300)
    assert s.min_free_mib == pytest.approx(700)
    assert s.total_mib == pytest.approx(6000)


def test_no_samples_is_an_error_not_zero():
    with pytest.raises(RuntimeError):
        VramSampler(read=lambda: (1, 2)).peak_used_mib


def test_context_manager_takes_at_least_start_and_stop_samples():
    counter = itertools.count()
    s = VramSampler(read=lambda: ((1000 - next(counter)) * MIB, 2000 * MIB), interval_s=0.001)
    with s:
        pass
    assert s.n_samples >= 2
    assert s.peak_used_mib >= 1000  # later samples have less free memory -> higher used


def test_headroom_is_total_minus_peak():
    s = VramSampler(read=lambda: (500 * MIB, 6000 * MIB))
    s.sample()
    assert s.headroom_mib == pytest.approx(500)
