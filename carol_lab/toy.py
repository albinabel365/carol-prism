"""A toy carol: the first phrase of "O Tannenbaum" (1824, public domain), synthesised.

Each note is a fundamental plus overtones at 2x, 3x, ... 8x its frequency.
"""
import numpy as np

NOTE_HZ = {"C4": 261.63, "E4": 329.63, "F4": 349.23, "G4": 392.00,
           "A4": 440.00, "Bb4": 466.16}

# (note, beats) in 3/4, beat = 0.5 s. "O Tan-nen-baum, O Tan-nen-baum, wie treu sind dei-ne Blät-ter"
MELODY = [("C4", 1), ("F4", .75), ("F4", .25), ("F4", 1.5), ("G4", .5),
          ("A4", .75), ("A4", .25), ("A4", 1.5), ("A4", .5), ("G4", .5), ("A4", .5),
          ("Bb4", 1), ("E4", 1), ("G4", 1), ("F4", 2)]
BEAT = 0.5


def note(f0, dur, sr, n_harm=8, harm_amps=None, fundamental=True):
    t = np.arange(int(dur * sr)) / sr
    amps = harm_amps if harm_amps is not None else [1 / k for k in range(1, n_harm + 1)]
    y = np.zeros_like(t)
    for k, a in enumerate(amps, start=1):
        if k == 1 and not fundamental:
            continue
        y += a * np.sin(2 * np.pi * f0 * k * t)
    a_n = int(0.02 * sr)
    r_n = min(int(0.12 * sr), len(t) // 2)  # release never longer than half the note (avoids clicks)
    env = np.ones_like(t)
    env[:a_n] = np.linspace(0, 1, a_n)
    env[-r_n:] = np.linspace(1, 0, r_n) ** 2
    env *= np.exp(-1.2 * t)
    return y * env


def toy_carol(sr=44100, n_harm=8, harm_amps=None, fundamental=True, tail=0.4):
    """Return (signal, schedule) with schedule = [(start, end, f0), ...]."""
    parts, sched, t0 = [], [], 0.25
    parts.append(np.zeros(int(t0 * sr)))
    for name, beats in MELODY:
        d = beats * BEAT
        f0 = NOTE_HZ[name]
        parts.append(note(f0, d, sr, n_harm, harm_amps, fundamental))
        sched.append((t0, t0 + d, f0))
        t0 += d
    parts.append(np.zeros(int(tail * sr)))
    y = np.concatenate(parts)
    return 0.3 * y / np.max(np.abs(y)), sched


def pure_tone(f, dur, sr=44100, amp=0.3):
    t = np.arange(int(dur * sr)) / sr
    return amp * np.sin(2 * np.pi * f * t)
