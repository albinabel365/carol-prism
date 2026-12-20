"""The ears: measurements made back in the sound (time) universe."""
import numpy as np
from scipy.signal import stft

N_FFT = 2048
HOP = 512


def loudness_db(x):
    return 20 * np.log10(np.sqrt(np.mean(np.square(x))) + 1e-12)


def brightness_hz(x, sr):
    """Spectral centroid: the 'balance point' of the spectrum (power-weighted)."""
    P = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / sr)
    return float(np.sum(f * P) / np.sum(P))


def _avg_spectrum(x, sr):
    f, _, Z = stft(x, sr, window="hann", nperseg=8192, noverlap=6144)
    return f, np.mean(np.abs(Z), axis=1)


def _log_spectrum(x, sr, fmin=80.0, fmax=4000.0, cents=10):
    f, S = _avg_spectrum(x, sr)
    n = int(1200 * np.log2(fmax / fmin) / cents)
    grid = fmin * 2 ** (np.arange(n) * cents / 1200)
    L = np.interp(grid, f, S)
    L = np.log1p(L / (L.max() + 1e-12) * 1000)
    return L


def pitch_shift_semitones(ref, x, sr, max_semis=6, cents=10):
    """Best shift (semitones) that lines x's log-frequency spectrum up with ref's,
    and the correlation at that shift (shape match: 1 = same sound, only moved)."""
    a = _log_spectrum(ref, sr, cents=cents)
    b = _log_spectrum(x, sr, cents=cents)
    max_lag = int(max_semis * 100 / cents)
    best = (-2.0, 0)
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            u, v = a[: len(a) - lag], b[lag:]
        else:
            u, v = a[-lag:], b[: len(b) + lag]
        r = np.corrcoef(u, v)[0, 1]
        if r > best[0]:
            best = (r, lag)
    return best[1] * cents / 100, float(best[0])


def onset_envelope(x, sr):
    """Spectral flux: how much new energy arrives in each 11.6 ms step."""
    _, _, Z = stft(x, sr, window="hann", nperseg=N_FFT, noverlap=N_FFT - HOP)
    M = np.log1p(np.abs(Z) * 100)
    flux = np.maximum(np.diff(M, axis=1), 0).sum(axis=0)
    return flux


def rhythm_match(ref, x, sr):
    a, b = onset_envelope(ref, sr), onset_envelope(x, sr)
    n = min(len(a), len(b))
    return float(np.corrcoef(a[:n], b[:n])[0, 1])


def snr_db(clean, test):
    n = min(len(clean), len(test))
    e = test[:n] - clean[:n]
    return 10 * np.log10(np.sum(clean[:n] ** 2) / (np.sum(e ** 2) + 1e-20))


def all_ears(ref, x, sr):
    semis, shape = pitch_shift_semitones(ref, x, sr)
    return dict(
        loudness_db=loudness_db(x),
        brightness_hz=brightness_hz(x, sr),
        pitch_shift_semitones=semis,
        shape_match=shape,
        rhythm_match=rhythm_match(ref, x, sr),
        duration_s=len(x) / sr,
    )


# ---------- single-voice ears (toy carol) ----------

def frame_pitch(x, sr, fmin=150, fmax=1000, frame=2048, hop=512):
    """Autocorrelation pitch per frame (works even when the fundamental is missing)."""
    out = []
    lo, hi = int(sr / fmax), int(sr / fmin)
    w = np.hanning(frame)
    for i in range(0, len(x) - frame, hop):
        seg = x[i:i + frame] * w
        if np.sqrt(np.mean(seg ** 2)) < 1e-3:
            out.append(np.nan)
            continue
        ac = np.fft.irfft(np.abs(np.fft.rfft(seg, 2 * frame)) ** 2)[:frame]
        ac /= ac[0]
        # first strong peak (avoid octave errors from picking a later peak)
        lag_rng = ac[lo:hi]
        thr = 0.85 * lag_rng.max()
        k = int(np.argmax(lag_rng >= thr)) + lo
        while k + 1 < hi and ac[k + 1] > ac[k]:
            k += 1
        out.append(sr / k)
    return np.array(out)


def harmonicity(x, sr, frame=4096, hop=1024):
    """Share of spectral energy that sits near whole-number multiples of the frame's
    best fundamental (searched 150-1000 Hz). 1 = perfectly harmonic."""
    vals = []
    w = np.hanning(frame)
    f = np.fft.rfftfreq(frame, 1 / sr)
    cand = np.arange(150, 1000, 1.0)
    for i in range(0, len(x) - frame, hop):
        seg = x[i:i + frame] * w
        if np.sqrt(np.mean(seg ** 2)) < 1e-3:
            continue
        P = np.abs(np.fft.rfft(seg)) ** 2
        band = (f > 100) & (f < 8000)
        tot = P[band].sum()
        best = 0
        for f0 in cand[::2]:
            h = f[band] / f0
            near = np.abs(h - np.round(h)) < 0.03
            near &= np.round(h) >= 1
            best = max(best, P[band][near].sum() / tot)
        vals.append(best)
    return float(np.mean(vals))
