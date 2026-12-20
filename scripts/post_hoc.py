"""POST-HOC checks (written after the scorecard; not part of the pre-registration).

1. A second pitch ear: chroma (12 pitch classes, octaves folded, every frame
   normalised). It ignores how bright or dull the sound is, which fooled the
   pre-registered log-spectrum ear in P2, P3 and P12.
2. P11: how much of the clean carol does the notch itself delete?

    python scripts/post_hoc.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import stft

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from carol_lab import audio_io, ears, edits  # noqa: E402

SR = 44100
R = 2 ** (2 / 12)


def chroma(x, sr=SR, fmin=100, fmax=4000):
    f, _, Z = stft(x, sr, window="hann", nperseg=8192, noverlap=8192 - 2048)
    P = np.abs(Z) ** 2
    band = (f >= fmin) & (f <= fmax)
    pc = np.round(12 * np.log2(f[band] / 440.0)).astype(int) % 12
    C = np.zeros((12, P.shape[1]))
    for c in range(12):
        C[c] = P[band][pc == c].sum(axis=0)
    C = np.sqrt(C)
    C /= C.sum(axis=0, keepdims=True) + 1e-12
    return C


def chroma_shift(ref, x):
    a, b = chroma(ref), chroma(x)
    n = min(a.shape[1], b.shape[1])
    if b.shape[1] != a.shape[1]:          # different duration: compare time-averaged profiles
        a_, b_ = a.mean(1), b.mean(1)
        scores = [np.corrcoef(a_, np.roll(b_, -s))[0, 1] for s in range(12)]
    else:
        scores = [np.corrcoef(a[:, :n].ravel(), np.roll(b[:, :n], -s, axis=0).ravel())[0, 1]
                  for s in range(12)]
    s = int(np.argmax(scores))
    return (s if s <= 6 else s - 12), float(max(scores))



def main():
    x = audio_io.load(ROOT / "audio" / "strip" / "carol_strip.wav", SR).astype(np.float64)
    out = {"chroma": {}}
    cases = {
        "p01_gain_half": edits.gain(x, .5),
        "p02_lowpass_1000": edits.lowpass(x, SR, 1000),
        "p03_highpass_300": edits.highpass(x, SR, 300),
        "p05_relabel_up2": edits.relabel(x, R),
        "p06_pitch_up2": edits.pitch_shift(x, SR, R),
        "p07_shift_100hz": edits.shift_hz(x, SR, 100),
        "p08_scramble_phase": edits.scramble_phase(x, 0),
        "p12a_keep5pct": edits.keep_strongest(x, SR, .05),
        "p12b_keep0p5pct": edits.keep_strongest(x, SR, .005),
    }
    for k, y in cases.items():
        s, r = chroma_shift(x, y)
        out["chroma"][k] = {"semitones": s, "match": r}
        print(f"{k:22s} chroma shift {s:+d}  match {r:.3f}")
    # P11: notch on the clean strip alone
    only = edits.notch(x, SR, [60, 120, 180], 1.0)
    out["p11_snr_notch_on_clean_db"] = ears.snr_db(x, only)
    print("P11 notch applied to clean strip: SNR", round(out["p11_snr_notch_on_clean_db"], 1), "dB")
    (ROOT / "results" / "post_hoc.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
