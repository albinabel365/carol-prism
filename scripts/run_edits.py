"""Run the 12 pre-registered edits (PROTOCOL.md), measure them, score them.

    python scripts/run_edits.py

Writes audio/edits/*.mp3, audio/listening/*.mp3 (blind codes), results/results.json,
results/scorecard.md
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from carol_lab import audio_io, ears, edits  # noqa: E402
from carol_lab.toy import toy_carol  # noqa: E402

SR = 44100
R = 2 ** (2 / 12)  # a whole tone: 1.1225


def save(name, y, folder="edits"):
    d = ROOT / "audio" / folder
    d.mkdir(parents=True, exist_ok=True)
    pk = np.max(np.abs(y))
    audio_io.save_mp3(d / f"{name}.mp3", y / pk * 0.95 if pk > 0.99 else y, SR)


def main():
    x = audio_io.load(ROOT / "audio" / "strip" / "carol_strip.wav", SR).astype(np.float64)
    base = ears.all_ears(x, x, SR)
    res = {"base": base, "edits": {}}
    E = res["edits"]

    def run(key, y, extra=None):
        m = ears.all_ears(x, y, SR)
        if extra:
            m.update(extra)
        E[key] = m
        save(key, y)
        print(key, {k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()})
        return y

    # P1 gain
    run("p01_gain_half", edits.gain(x, 0.5))
    # P2 low-pass
    run("p02_lowpass_1000", edits.lowpass(x, SR, 1000))
    # P3 high-pass
    run("p03_highpass_300", edits.highpass(x, SR, 300))
    # P5 relabel
    run("p05_relabel_up2", edits.relabel(x, R))
    # P6 phase vocoder
    y6 = run("p06_pitch_up2", edits.pitch_shift(x, SR, R))
    # P7 +100 Hz slide
    run("p07_shift_100hz", edits.shift_hz(x, SR, 100))
    # P8 phase scramble
    run("p08_scramble_phase", edits.scramble_phase(x, seed=0))
    # P9 delay 1 s
    y9 = edits.delay(x, SR, 1.0)
    xc = np.fft.irfft(np.fft.rfft(y9) * np.conj(np.fft.rfft(x)), len(x))
    lag = int(np.argmax(xc))
    mag_diff = float(np.max(np.abs(np.abs(np.fft.rfft(y9)) - np.abs(np.fft.rfft(x)))) /
                     np.max(np.abs(np.fft.rfft(x))))
    run("p09_delay_1s", y9, {"lag_s": lag / SR, "mag_rel_diff": mag_diff})
    # P10 conjugate
    y10 = edits.conjugate(x)
    rev = np.roll(x[::-1], 1)
    run("p10_conjugate", y10, {"corr_with_reversed": float(np.corrcoef(y10, rev)[0, 1])})
    # P11 hum then notch
    xh = edits.add_hum(x, SR)
    yn = edits.notch(xh, SR, [60, 120, 180], width=1.0)
    save("p11a_with_hum", xh)
    run("p11b_hum_notched", yn, {"snr_with_hum_db": ears.snr_db(x, xh),
                                 "snr_after_notch_db": ears.snr_db(x, yn)})
    # P12 strongest coefficients
    run("p12a_keep5pct", edits.keep_strongest(x, SR, 0.05))
    run("p12b_keep0p5pct", edits.keep_strongest(x, SR, 0.005))

    # ---- toy carol: P4 and P7 ----
    toy, sched = toy_carol(SR)
    save("toy_original", toy)
    toy_nf = edits.remove_fundamental_schedule(toy, SR, sched)
    save("p04_toy_no_fundamental", toy_nf)
    p0, p1 = ears.frame_pitch(toy, SR), ears.frame_pitch(toy_nf, SR)
    ok = ~np.isnan(p0) & ~np.isnan(p1)
    same = np.abs(1200 * np.log2(p1[ok] / p0[ok])) < 50
    # energy left at the fundamentals
    f0_energy = []
    for s, e, f0 in sched:
        a, b = int(s * SR), int(e * SR)
        f0_energy.append((ears_tone(toy[a:b], f0), ears_tone(toy_nf[a:b], f0)))
    f0_left = float(np.mean([b / a for a, b in f0_energy]))
    toy_sh = edits.shift_hz(toy, SR, 100)
    save("p07_toy_shift_100hz", toy_sh)
    toy_ps = edits.pitch_shift(toy, SR, R)
    save("p06_toy_pitch_up2", toy_ps)
    res["toy"] = {
        "p04_frames_same_pitch": float(same.mean()), "p04_n_frames": int(ok.sum()),
        "p04_fundamental_amplitude_left": f0_left,
        "harmonicity_original": ears.harmonicity(toy, SR),
        "harmonicity_shift100": ears.harmonicity(toy_sh, SR),
        "harmonicity_pitch_up2": ears.harmonicity(toy_ps, SR),
    }
    print("toy", res["toy"])

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=2))
    score(res, out)
    listening_set()


def ears_tone(seg, f):
    n = np.arange(len(seg))
    return float(np.abs(np.sum(seg * np.exp(-2j * np.pi * f * n / SR))) * 2 / len(seg))


def score(res, out):
    b, E, T = res["base"], res["edits"], res["toy"]
    rows = []

    def add(p, held, measured):
        rows.append((p, "held" if held else "FAILED", measured))

    e = E["p01_gain_half"]
    d = e["loudness_db"] - b["loudness_db"]
    db = e["brightness_hz"] / b["brightness_hz"] - 1
    add("P1 gain x0.5", abs(d + 6.02) <= 0.05 and abs(db) < .005 and e["rhythm_match"] >= .99
        and e["pitch_shift_semitones"] == 0,
        f"loudness {d:+.2f} dB, brightness {db*100:+.2f}%, rhythm {e['rhythm_match']:.3f}, pitch {e['pitch_shift_semitones']:+.1f}")
    e = E["p02_lowpass_1000"]
    d = e["loudness_db"] - b["loudness_db"]
    db = e["brightness_hz"] / b["brightness_hz"] - 1
    add("P2 delete > 1 kHz", db <= -.40 and e["pitch_shift_semitones"] == 0 and e["rhythm_match"] >= .6 and d > -3,
        f"brightness {db*100:+.1f}%, pitch {e['pitch_shift_semitones']:+.1f}, rhythm {e['rhythm_match']:.2f}, loudness {d:+.2f} dB")
    e = E["p03_highpass_300"]
    d = e["loudness_db"] - b["loudness_db"]
    db = e["brightness_hz"] / b["brightness_hz"] - 1
    add("P3 delete < 300 Hz", e["pitch_shift_semitones"] == 0 and db > 0 and d > -6,
        f"pitch {e['pitch_shift_semitones']:+.1f}, brightness {db*100:+.1f}%, loudness {d:+.2f} dB")
    add("P4 toy: no fundamental", T["p04_frames_same_pitch"] >= .9,
        f"{T['p04_frames_same_pitch']*100:.1f}% of {T['p04_n_frames']} frames same pitch; fundamental amplitude left {T['p04_fundamental_amplitude_left']*100:.1f}%")
    e = E["p05_relabel_up2"]
    add("P5 relabel x1.1225", abs(e["pitch_shift_semitones"] - 2) <= .2 and abs(e["duration_s"] - b["duration_s"] / R) < .02,
        f"pitch {e['pitch_shift_semitones']:+.1f} st, duration {e['duration_s']:.2f} s (from {b['duration_s']:.2f})")
    e6 = E["p06_pitch_up2"]
    add("P6 phase vocoder x1.1225", abs(e6["pitch_shift_semitones"] - 2) <= .2 and abs(e6["duration_s"] / b["duration_s"] - 1) <= .01 and e6["rhythm_match"] >= .6,
        f"pitch {e6['pitch_shift_semitones']:+.1f} st, duration {e6['duration_s']:.2f} s, rhythm {e6['rhythm_match']:.2f}, shape {e6['shape_match']:.3f}")
    e7 = E["p07_shift_100hz"]
    add("P7 slide +100 Hz", e7["shape_match"] < e6["shape_match"] and T["harmonicity_shift100"] < .5,
        f"shape {e7['shape_match']:.3f} vs {e6['shape_match']:.3f} (P6); toy harmonicity {T['harmonicity_original']:.2f} -> {T['harmonicity_shift100']:.2f}")
    e = E["p08_scramble_phase"]
    d = e["loudness_db"] - b["loudness_db"]
    db = e["brightness_hz"] / b["brightness_hz"] - 1
    add("P8 scramble phase", abs(d) <= .1 and abs(db) <= .01 and e["rhythm_match"] < .2,
        f"loudness {d:+.3f} dB, brightness {db*100:+.2f}%, rhythm {e['rhythm_match']:.3f}")
    e = E["p09_delay_1s"]
    add("P9 phase twist = delay", abs(e["lag_s"] - 1) < 1e-3 and e["mag_rel_diff"] < 1e-9,
        f"lag {e['lag_s']:.4f} s, magnitude diff {e['mag_rel_diff']:.1e}")
    e = E["p10_conjugate"]
    add("P10 conjugate = reverse", e["corr_with_reversed"] >= .999, f"corr {e['corr_with_reversed']:.6f}")
    e = E["p11b_hum_notched"]
    add("P11 hum notch", e["snr_with_hum_db"] < 10 and e["snr_after_notch_db"] >= 30,
        f"SNR {e['snr_with_hum_db']:.1f} dB -> {e['snr_after_notch_db']:.1f} dB")
    a, c = E["p12a_keep5pct"], E["p12b_keep0p5pct"]
    add("P12 keep strongest 5% / 0.5%", a["rhythm_match"] >= .8 and a["shape_match"] >= .95 and
        c["rhythm_match"] < a["rhythm_match"] and c["shape_match"] < a["shape_match"] and c["pitch_shift_semitones"] == 0,
        f"5%: rhythm {a['rhythm_match']:.2f}, shape {a['shape_match']:.3f}; 0.5%: rhythm {c['rhythm_match']:.2f}, shape {c['shape_match']:.3f}, pitch {c['pitch_shift_semitones']:+.1f}")
    held = sum(r[1] == "held" for r in rows)
    md = [f"# Scorecard: {held} of {len(rows)} predictions held\n", "| Prediction | Result | Measured |", "|---|---|---|"]
    md += [f"| {p} | {h} | {m} |" for p, h, m in rows]
    (out / "scorecard.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    res["scorecard"] = rows
    (out / "results.json").write_text(json.dumps(res, indent=2))
    print("\n".join(md))


def listening_set():
    """Copy the edits under neutral codes for a blind listening check."""
    import shutil
    src = ROOT / "audio" / "edits"
    names = sorted(p.stem for p in src.glob("p*.mp3") if not p.stem.startswith("p11a"))
    rng = np.random.default_rng(2025)
    order = rng.permutation(len(names))
    dst = ROOT / "audio" / "listening"
    dst.mkdir(parents=True, exist_ok=True)
    key = {}
    for i, j in enumerate(order):
        code = f"L{i+1:02d}"
        shutil.copy(src / f"{names[j]}.mp3", dst / f"{code}.mp3")
        key[code] = names[j]
    (ROOT / "results" / "listening_key.json").write_text(json.dumps(key, indent=2))


if __name__ == "__main__":
    main()
