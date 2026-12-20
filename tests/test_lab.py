"""Sanity checks: the hand-built prism equals numpy's, and the simple edits are exact."""
import numpy as np

from carol_lab import edits, fourier
from carol_lab.toy import toy_carol

SR = 8000


def test_hand_fft_matches_numpy():
    rng = np.random.default_rng(1)
    x = rng.normal(size=64)
    ref = np.fft.fft(x)
    assert np.allclose(fourier.dft_naive(x), ref, atol=1e-9)
    assert np.allclose(fourier.fft_recursive(x), ref, atol=1e-9)


def test_round_trip_is_lossless():
    x = np.random.default_rng(2).normal(size=10_000)
    assert np.allclose(np.fft.irfft(np.fft.rfft(x), len(x)), x, atol=1e-12)


def test_gain_and_delay_and_conjugate():
    x = np.random.default_rng(3).normal(size=8000)
    assert np.allclose(edits.gain(x, 0.5), 0.5 * x)
    assert np.allclose(edits.delay(x, SR, 0.25), np.roll(x, 2000), atol=1e-9)
    rev = np.roll(x[::-1], 1)          # x[(-n) mod N]
    assert np.allclose(edits.conjugate(x), rev, atol=1e-9)


def test_phase_scramble_keeps_magnitudes():
    x = np.random.default_rng(4).normal(size=8000)
    y = edits.scramble_phase(x)
    assert np.allclose(np.abs(np.fft.rfft(y)), np.abs(np.fft.rfft(x)), atol=1e-8)


def test_toy_carol_runs():
    y, sched = toy_carol(SR)
    assert len(sched) == 15 and np.max(np.abs(y)) <= 0.31
