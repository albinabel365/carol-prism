"""The prism, built by hand.

dft_naive    : the slow, honest way. Test the signal against every pure tone.
fft_recursive: the Cooley-Tukey trick. Split into even and odd samples, reuse work.

Both return exactly what numpy.fft.fft returns; tests check that.
"""
import cmath
import math

import numpy as np


def dft_naive(x):
    """O(N^2). For each frequency k: multiply the signal by a pure tone and add up."""
    N = len(x)
    out = []
    for k in range(N):
        s = 0j
        for n in range(N):
            s += x[n] * cmath.exp(-2j * math.pi * k * n / N)
        out.append(s)
    return out


def fft_recursive(x):
    """O(N log N), N a power of two.

    The DFT of N samples = the DFT of the even samples and the DFT of the odd
    samples (each half the size), glued with one 'twiddle' turn per frequency.
    """
    N = len(x)
    if N == 1:
        return [complex(x[0])]
    if N % 2:
        raise ValueError("length must be a power of two")
    even = fft_recursive(x[0::2])
    odd = fft_recursive(x[1::2])
    out = [0j] * N
    for k in range(N // 2):
        t = cmath.exp(-2j * math.pi * k / N) * odd[k]
        out[k] = even[k] + t
        out[k + N // 2] = even[k] - t
    return out


def count_ops(N):
    """Complex multiplications: naive DFT vs radix-2 FFT."""
    return N * N, (N // 2) * int(math.log2(N))


def tone_test(x, sr, freq):
    """One 'tuning-fork test': how much of `freq` is in x? (= one DFT bin, any freq)."""
    n = np.arange(len(x))
    return np.abs(np.sum(x * np.exp(-2j * np.pi * freq * n / sr))) * 2 / len(x)
