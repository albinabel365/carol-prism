"""Time the slow DFT against the hand-written FFT (both pure Python) and numpy.

    python scripts/bench_fft.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from carol_lab import fourier  # noqa: E402


def t(fn, x, reps):
    best = 1e9
    for _ in range(reps):
        s = time.perf_counter()
        fn(x)
        best = min(best, time.perf_counter() - s)
    return best


def main():
    rows = []
    rng = np.random.default_rng(0)
    for p in range(6, 13):
        N = 2 ** p
        x = rng.normal(size=N)
        xl = list(x)
        naive = t(fourier.dft_naive, xl, 1) if N <= 2048 else None
        fast = t(fourier.fft_recursive, xl, 3)
        npy = t(np.fft.fft, x, 20)
        a, b = fourier.count_ops(N)
        rows.append(dict(N=N, naive_s=naive, fft_s=fast, numpy_s=npy, ops_naive=a, ops_fft=b))
        print(rows[-1])
    a, b = fourier.count_ops(2 ** 20)
    print("1M samples (~24 s of CD audio): naive", a, "fft", b, "ratio", a / b)
    (ROOT / "results" / "bench_fft.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
