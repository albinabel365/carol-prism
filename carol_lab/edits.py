"""Edits made in the frequency universe.

Every function here takes a sound (time universe), goes through the prism
(FFT), changes the coefficients, and comes back (inverse FFT).

Two kinds of prism:
  * the whole-song prism: one FFT of the entire clip (np.fft.rfft)
  * the short-window prism: many small FFTs, one per ~46 ms (STFT)
"""
import numpy as np
from scipy.signal import stft, istft, resample

N_FFT = 2048
HOP = 512


# ---------- whole-song prism ----------

def _freqs(N, sr):
    return np.fft.rfftfreq(N, 1 / sr)


def gain(x, g):
    """The Bellringer: multiply every coefficient by g."""
    X = np.fft.rfft(x)
    return np.fft.irfft(X * g, len(x))


def keep_band(x, sr, lo=0.0, hi=None):
    """Delete every coefficient outside [lo, hi] Hz."""
    X = np.fft.rfft(x)
    f = _freqs(len(x), sr)
    hi = sr / 2 if hi is None else hi
    X[(f < lo) | (f > hi)] = 0
    return np.fft.irfft(X, len(x))


def lowpass(x, sr, cutoff):
    return keep_band(x, sr, 0, cutoff)


def highpass(x, sr, cutoff):
    return keep_band(x, sr, cutoff, None)


def band_gain(x, sr, lo, hi, g):
    """Multiply only the coefficients between lo and hi Hz by g (an EQ band)."""
    X = np.fft.rfft(x)
    f = _freqs(len(x), sr)
    X[(f >= lo) & (f <= hi)] *= g
    return np.fft.irfft(X, len(x))


def relabel(x, ratio):
    """Keep every coefficient, but tell the inverse prism the clip is `ratio`x shorter.

    Bar k used to mean k*sr/N Hz; now it means k*sr/L Hz with L = N/ratio.
    Every frequency is multiplied by `ratio`, and the clip gets shorter: the
    old record-player trick, done in the frequency universe.
    """
    N = len(x)
    L = int(round(N / ratio))
    X = np.fft.rfft(x)
    Y = X[: L // 2 + 1].copy()
    return np.fft.irfft(Y, L) * (L / N)


def shift_hz(x, sr, delta):
    """Slide every coefficient up by `delta` Hz (adds, does not multiply)."""
    N = len(x)
    X = np.fft.rfft(x)
    dk = int(round(delta * N / sr))
    Y = np.zeros_like(X)
    if dk >= 0:
        Y[dk:] = X[: len(X) - dk]
    else:
        Y[: len(X) + dk] = X[-dk:]
    return np.fft.irfft(Y, N)


def scramble_phase(x, seed=0):
    """Keep every magnitude, throw away every phase."""
    rng = np.random.default_rng(seed)
    X = np.fft.rfft(x)
    ph = rng.uniform(-np.pi, np.pi, len(X))
    ph[0] = 0
    if len(x) % 2 == 0:
        ph[-1] = 0
    return np.fft.irfft(np.abs(X) * np.exp(1j * ph), len(x))


def delay(x, sr, seconds):
    """Twist phase k by -2*pi*k*s/N: the whole clip moves s samples later (circularly)."""
    N = len(x)
    s = seconds * sr
    k = np.arange(N // 2 + 1)
    X = np.fft.rfft(x)
    return np.fft.irfft(X * np.exp(-2j * np.pi * k * s / N), N)


def conjugate(x):
    """Flip the sign of every phase. The clip plays backwards."""
    X = np.fft.rfft(x)
    return np.fft.irfft(np.conj(X), len(x))


def notch(x, sr, freqs, width=1.0):
    """Delete the coefficients within +-width Hz of each frequency."""
    X = np.fft.rfft(x)
    f = _freqs(len(x), sr)
    for f0 in freqs:
        X[np.abs(f - f0) <= width] = 0
    return np.fft.irfft(X, len(x))


def add_hum(x, sr, f0=60.0, amps=(0.05, 0.03, 0.02)):
    """The Furnace: a mains hum at f0 and its first harmonics, added in time."""
    t = np.arange(len(x)) / sr
    h = sum(a * np.sin(2 * np.pi * f0 * (i + 1) * t) for i, a in enumerate(amps))
    return x + h


# ---------- short-window prism ----------

def stft_c(x, sr, n_fft=N_FFT, hop=HOP):
    f, t, Z = stft(x, sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop)
    return f, t, Z


def istft_c(Z, sr, n_fft=N_FFT, hop=HOP, length=None):
    _, y = istft(Z, sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop)
    if length is not None:
        y = y[:length] if len(y) >= length else np.pad(y, (0, length - len(y)))
    return y


def _pv_stretch(Z, rate, hop, n_fft):
    """Phase vocoder: play the frames `rate`x faster while keeping each tone's pitch."""
    n_bins, n_frames = Z.shape
    steps = np.arange(0, n_frames - 1, rate)
    expected = 2 * np.pi * hop * np.arange(n_bins) / n_fft
    phase = np.angle(Z[:, 0])
    out = np.zeros((n_bins, len(steps)), dtype=complex)
    for i, s in enumerate(steps):
        a, frac = int(s), s - int(s)
        c0, c1 = Z[:, a], Z[:, a + 1]
        mag = (1 - frac) * np.abs(c0) + frac * np.abs(c1)
        out[:, i] = mag * np.exp(1j * phase)
        dphi = np.angle(c1) - np.angle(c0) - expected
        dphi -= 2 * np.pi * np.round(dphi / (2 * np.pi))
        phase = phase + expected + dphi
    return out


def pitch_shift(x, sr, ratio, n_fft=N_FFT, hop=HOP):
    """Raise pitch by `ratio`, keep duration: stretch with the phase vocoder, then relabel."""
    _, _, Z = stft_c(x, sr, n_fft, hop)
    Zs = _pv_stretch(Z, 1 / ratio, hop, n_fft)
    y_long = istft_c(Zs, sr, n_fft, hop)
    y = resample(y_long, len(x))  # resample = FFT crop: the same 'relabel' trick
    return y


def keep_strongest(x, sr, frac, n_fft=N_FFT, hop=HOP):
    """Short-window prism: keep only the strongest `frac` of all coefficients."""
    _, _, Z = stft_c(x, sr, n_fft, hop)
    mag = np.abs(Z)
    thr = np.quantile(mag, 1 - frac)
    Z = np.where(mag >= thr, Z, 0)
    return istft_c(Z, sr, n_fft, hop, len(x))


def remove_fundamental_schedule(x, sr, notes, width_ratio=0.25, n_fft=4096, hop=256):
    """Toy carol: in each note's frames, delete the bins around that note's fundamental.

    notes: list of (start_s, end_s, f0_hz) from the score.
    """
    f, t, Z = stft_c(x, sr, n_fft, hop)
    for s, e, f0 in notes:
        cols = (t >= s - 0.05) & (t <= e + 0.05)
        rows = np.abs(f - f0) <= f0 * width_ratio
        Z[np.ix_(rows, cols)] = 0
    return istft_c(Z, sr, n_fft, hop, len(x))
