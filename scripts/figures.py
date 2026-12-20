"""Draw every diagram for the article into diagrams/.

    python scripts/figures.py            (needs results/ from run_edits.py, post_hoc.py, bench_fft.py)
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch  # noqa: E402
from scipy.signal import stft  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from carol_lab import audio_io, ears, edits  # noqa: E402
from carol_lab.toy import toy_carol, note, NOTE_HZ, MELODY, BEAT  # noqa: E402

SR = 44100
R = 2 ** (2 / 12)
OUT = ROOT / "diagrams"
OUT.mkdir(exist_ok=True)

CREAM, PAPER = "#FBF7EE", "#F4EFE3"
NAVY, BLUE, LBLUE = "#14305A", "#2B5C9E", "#9DB3D6"
RUST, SAND, GREEN = "#C65D3B", "#EBD7B0", "#3E8E7E"
PURPLE, AMBER, GREY = "#7A5C99", "#D49A2A", "#7D7D7D"
CMAP = LinearSegmentedColormap.from_list("prism", [CREAM, LBLUE, BLUE, NAVY, "#0B1A33"])

plt.rcParams.update({
    "figure.facecolor": CREAM, "axes.facecolor": CREAM, "savefig.facecolor": CREAM,
    "axes.edgecolor": NAVY, "axes.labelcolor": NAVY, "xtick.color": NAVY, "ytick.color": NAVY,
    "text.color": NAVY, "font.size": 12, "axes.titlesize": 14, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans",
})


def save(fig, name):
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def spec(ax, x, sr=SR, fmax=4000, n=4096, hop=512, vmin=-70, title=None, t_max=None):
    f, t, Z = stft(x, sr, window="hann", nperseg=n, noverlap=n - hop)
    D = 20 * np.log10(np.abs(Z) + 1e-9)
    D -= D.max()
    ax.pcolormesh(t, f, D, cmap=CMAP, vmin=vmin, vmax=0, shading="auto", rasterized=True)
    ax.set_ylim(0, fmax)
    if t_max:
        ax.set_xlim(0, t_max)
    ax.set_ylabel("frequency (Hz)")
    if title:
        ax.set_title(title, loc="left")


def smooth_db(f, m, lo, hi, k=400):
    """Smooth the full dB curve first, then crop (avoids edge artefacts)."""
    sm = np.convolve(m, np.ones(k) / k, mode="same")
    sel = (f > lo) & (f < hi)
    return f[sel], m[sel], sm[sel]


def mag_db(x, sr=SR):
    X = np.abs(np.fft.rfft(x)) / len(x)
    return np.fft.rfftfreq(len(x), 1 / sr), 20 * np.log10(X + 1e-12)


def smooth(y, k=200):
    return np.convolve(y, np.ones(k) / k, mode="same")


def card(ax, x0, y0, w, h, fc, ec=NAVY, lw=1.5):
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.02,rounding_size=0.03",
                                fc=fc, ec=ec, lw=lw))


# ----------------------------------------------------------------------------
def fig_two_universes():
    fig, ax = plt.subplots(figsize=(13, 6.2))
    ax.set_xlim(0, 13); ax.set_ylim(0, 6.2); ax.axis("off")
    card(ax, 0.3, 0.6, 5.2, 4.6, PAPER)
    card(ax, 7.5, 0.6, 5.2, 4.6, "#EEF2F8")
    ax.text(2.9, 5.6, "The Sound Universe", ha="center", fontsize=18, weight="bold")
    ax.text(2.9, 5.3, "(time: what your ears get)", ha="center", fontsize=12, color=BLUE)
    ax.text(10.1, 5.6, "The Prism Universe", ha="center", fontsize=18, weight="bold")
    ax.text(10.1, 5.3, "(frequency: what the FFT gives)", ha="center", fontsize=12, color=BLUE)
    toy, _ = toy_carol(SR)
    seg = toy[int(0.3 * SR):int(0.3 * SR) + 700]
    xs = np.linspace(0.6, 5.2, len(seg))
    ax.plot(xs, 3.6 + seg / np.abs(seg).max() * 0.95, color=NAVY, lw=1.6)
    ax.text(2.9, 1.15, "a list of air-pressure numbers,\n44,100 every second.\nOne number per moment.",
            ha="center", fontsize=12)
    amps = [1 / k for k in range(1, 9)]
    for k, a in enumerate(amps):
        ax.add_patch(plt.Rectangle((8.0 + k * 0.55, 2.4), 0.35, a * 2.3, color=BLUE))
    ax.plot([7.8, 12.5], [2.4, 2.4], color=NAVY, lw=1)
    ax.text(10.1, 1.1, "a list of pure tones:\nhow strong each one is (magnitude)\nand when it starts (phase).",
            ha="center", fontsize=12)
    ax.add_patch(FancyArrowPatch((5.6, 3.9), (7.4, 3.9), arrowstyle="-|>", mutation_scale=28, lw=2.5, color=RUST))
    ax.add_patch(FancyArrowPatch((7.4, 2.4), (5.6, 2.4), arrowstyle="-|>", mutation_scale=28, lw=2.5, color=GREEN))
    ax.text(6.5, 4.15, "FFT", ha="center", fontsize=15, weight="bold", color=RUST)
    ax.text(6.5, 4.55, "through the prism", ha="center", fontsize=10, color=RUST)
    ax.text(6.5, 1.95, "inverse FFT", ha="center", fontsize=14, weight="bold", color=GREEN)
    ax.text(6.5, 1.6, "back to the street", ha="center", fontsize=10, color=GREEN)
    ax.text(6.5, 0.15, "Same song, two costumes. Nothing is lost on the trip: there and back is exact.",
            ha="center", fontsize=12, style="italic")
    save(fig, "03_two_universes_map.png")


def fig_sound_is_numbers(x):
    fig, axs = plt.subplots(2, 1, figsize=(13, 6.5), gridspec_kw={"height_ratios": [1, 1]})
    t = np.arange(len(x)) / SR
    axs[0].plot(t, x, color=NAVY, lw=0.3)
    a = 2.95
    axs[0].axvspan(a, a + 0.02, color=RUST, alpha=0.35)
    axs[0].set_title("Our 20-second strip of \"O Tannenbaum\" (U.S. Army Band chorus, public domain)", loc="left")
    axs[0].set_xlabel("time (s)"); axs[0].set_ylabel("air pressure")
    i0, i1 = int(a * SR), int((a + 0.02) * SR)
    tt = t[i0:i1] * 1000
    axs[1].plot(tt, x[i0:i1], color=LBLUE, lw=1)
    axs[1].plot(tt[::4], x[i0:i1:4], "o", ms=3, color=RUST)
    axs[1].set_title("Zoom on 20 milliseconds: every dot is one measurement (only every 4th dot shown)", loc="left")
    axs[1].set_xlabel("time (ms)"); axs[1].set_ylabel("air pressure")
    fig.tight_layout()
    save(fig, "04_sound_is_numbers.png")


def fig_pure_tones():
    f0 = NOTE_HZ["F4"]
    t = np.arange(int(0.012 * SR)) / SR
    parts = [(1, 1.0, BLUE), (2, 0.5, GREEN), (3, 1 / 3, AMBER)]
    fig = plt.figure(figsize=(13, 7))
    gs = fig.add_gridspec(4, 2, width_ratios=[1.6, 1], hspace=0.5, wspace=0.25)
    total = np.zeros_like(t)
    for i, (k, a, c) in enumerate(parts):
        y = a * np.sin(2 * np.pi * k * f0 * t)
        total += y
        ax = fig.add_subplot(gs[i, 0])
        ax.plot(t * 1000, y, color=c, lw=2); ax.set_ylim(-1.1, 1.1); ax.set_yticks([])
        ax.set_title(f"pure tone {k}: {k*f0:.0f} Hz, strength {a:.2f}", loc="left", fontsize=12)
        ax.set_xticklabels([])
    ax = fig.add_subplot(gs[3, 0])
    ax.plot(t * 1000, total, color=NAVY, lw=2.2); ax.set_yticks([])
    ax.set_title("add them up: one richer note (the shape is new, the repeat rate is still 349 Hz)", loc="left", fontsize=12)
    ax.set_xlabel("time (ms)")
    ax = fig.add_subplot(gs[:, 1])
    for k, a, c in parts:
        ax.bar(k * f0, a, width=60, color=c)
        ax.text(k * f0, a + 0.03, f"{k*f0:.0f} Hz", ha="center", fontsize=11)
    ax.set_xlim(0, 1300); ax.set_ylim(0, 1.2)
    ax.set_xlabel("frequency (Hz)"); ax.set_ylabel("strength")
    ax.set_title("The same note in the\nprism universe: three bars", loc="left")
    save(fig, "05_pure_tones_add_up.png")


def fig_tuning_fork():
    _s = steady(NOTE_HZ["F4"], 0.2)
    n4 = int(round(4 * SR / NOTE_HZ["F4"]))
    toy_note = _s[len(_s) // 2:len(_s) // 2 + n4] / np.abs(_s).max()
    t = np.arange(len(toy_note)) / SR
    fig, axs = plt.subplots(4, 2, figsize=(13, 8.5), sharex=True)
    for col, (ftest, lab) in enumerate([(NOTE_HZ["F4"], "test tone 349 Hz (it IS in the note)"),
                                        (1.5 * NOTE_HZ["F4"], "test tone 524 Hz (between two rungs: NOT in the note)")]):
        test = np.sin(2 * np.pi * ftest * t)
        test = np.sin(2 * np.pi * ftest * t + 0.0)
        prod = toy_note * test
        run = np.cumsum(prod) / SR * 1000
        axs[0, col].plot(t * 1000, toy_note, color=NAVY); axs[0, col].set_title(lab, loc="left")
        axs[1, col].plot(t * 1000, test, color=RUST)
        axs[2, col].fill_between(t * 1000, prod, where=prod >= 0, color=GREEN, alpha=0.8)
        axs[2, col].fill_between(t * 1000, prod, where=prod < 0, color=RUST, alpha=0.6)
        axs[3, col].plot(t * 1000, run, color=BLUE, lw=2.4)
        axs[3, col].axhline(0, color=GREY, lw=0.8)
        axs[3, col].set_xlabel("time (ms)")
        axs[3, col].text(t[-1] * 1000, run[-1], f"  score {run[-1]:.3f}", va="center", fontsize=12, weight="bold")
        for r in range(4):
            axs[r, col].set_yticks([])
    for r, lab in enumerate(["the note", "the test tone", "multiply,\nmoment by moment", "running total"]):
        axs[r, 0].set_ylabel(lab, fontsize=11)
    fig.suptitle("The tuning-fork test: multiply, then add. Matching tones pile up; strangers cancel out.",
                 x=0.01, ha="left", fontsize=14, weight="bold")
    fig.tight_layout()
    save(fig, "06_tuning_fork_test.png")


def fig_butterfly():
    fig, ax = plt.subplots(figsize=(13, 7.5))
    ax.axis("off")
    order = [0, 4, 2, 6, 1, 5, 3, 7]
    ys = np.arange(8)[::-1]
    xs = [0, 2.6, 5.2, 7.8]
    for i, n in enumerate(order):
        ax.text(xs[0] - 0.25, ys[i], f"x{n}", ha="right", va="center", fontsize=13, weight="bold")
    for i in range(8):
        ax.text(xs[3] + 0.25, ys[i], f"X{i}", ha="left", va="center", fontsize=13, weight="bold", color=RUST)
    cols = [LBLUE, BLUE, NAVY]
    for s in range(3):
        span = 2 ** s
        for g in range(0, 8, 2 * span):
            for j in range(span):
                a, b = g + j, g + j + span
                for src, dst in [(a, a), (a, b), (b, a), (b, b)]:
                    ax.plot([xs[s], xs[s + 1]], [ys[src], ys[dst]], color=cols[s], lw=1.8)
        for i in range(8):
            ax.plot(xs[s + 1], ys[i], "o", color=cols[s], ms=8)
    for i in range(8):
        ax.plot(xs[0], ys[i], "o", color=GREY, ms=8)
    labs = ["Level 1: 4 pairs\n(2-point prisms)", "Level 2: 2 groups of 4", "Level 3: 1 group of 8"]
    for s in range(3):
        ax.text((xs[s] + xs[s + 1]) / 2, 7.9, labs[s], ha="center", fontsize=12, color=cols[s], weight="bold")
    ax.text(3.9, -1.2, "Each crossing is one 'butterfly':  top = E + w·O,   bottom = E − w·O.\n"
            "One multiplication (w·O) feeds two answers. 3 levels × 4 butterflies = 12 multiplications, not 64.",
            ha="center", fontsize=12.5)
    ax.text(-1.2, 3.5, "samples,\nshuffled\neven/odd", ha="center", va="center", fontsize=11, color=GREY)
    ax.text(9.2, 3.5, "pure-tone\nscores", ha="center", va="center", fontsize=11, color=RUST)
    ax.set_xlim(-2, 10); ax.set_ylim(-2, 8.6)
    save(fig, "07_fft_butterfly.png")


def fig_cost(bench):
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.2))
    N = np.array([r["N"] for r in bench])
    nv = np.array([r["naive_s"] if r["naive_s"] else np.nan for r in bench])
    ff = np.array([r["fft_s"] for r in bench])
    nu = np.array([r["numpy_s"] for r in bench])
    ax = axs[0]
    ax.loglog(N, nv, "o-", color=RUST, lw=2.4, label="slow DFT (every test, by hand)")
    ax.loglog(N, ff, "o-", color=BLUE, lw=2.4, label="FFT (even/odd trick, by hand)")
    ax.loglog(N, nu, "o--", color=GREEN, lw=2, label="FFT in a tuned library (numpy)")
    ax.set_xlabel("number of samples"); ax.set_ylabel("seconds on a laptop")
    ax.set_title("Measured: plain Python on a laptop", loc="left")
    ax.set_ylim(3e-7, 300)
    ax.legend(frameon=False, fontsize=10.5, loc="lower right")
    i = list(N).index(2048)
    ax.annotate(f"{nv[i]:.0f} s vs {ff[i]:.3f} s\n≈ {nv[i]/ff[i]:,.0f}× faster", (2048, nv[i]), (70, 20),
                fontsize=11, arrowprops=dict(arrowstyle="->", color=NAVY))
    ax = axs[1]
    n = 2 ** 20
    a, b = n * n, (n // 2) * 20
    ax.barh([1, 0], [a, b], color=[RUST, BLUE])
    ax.set_xscale("log")
    ax.set_yticks([1, 0]); ax.set_yticklabels(["slow DFT", "FFT"])
    ax.text(a, 1, f"  {a/1e12:.1f} trillion", va="center", fontsize=12, ha="right", color="white", weight="bold")
    ax.text(b, 0, f"  {b/1e6:.1f} million", va="center", fontsize=12)
    ax.set_xlim(1e6, 3e12)
    ax.set_xlabel("multiplications (log scale)")
    ax.set_title("Our 20 s strip (≈1 million samples)", loc="left")
    fig.tight_layout()
    save(fig, "08_fft_cost.png")


def fig_strip_views(x):
    fig, axs = plt.subplots(3, 1, figsize=(13, 10), gridspec_kw={"height_ratios": [0.8, 1, 1.3]})
    t = np.arange(len(x)) / SR
    axs[0].plot(t, x, color=NAVY, lw=0.3); axs[0].set_xlim(0, 20)
    axs[0].set_title("① Sound universe: air pressure over time", loc="left"); axs[0].set_xlabel("time (s)")
    f, m = mag_db(x)
    fs, ms, sm = smooth_db(f, m, 60, 8000)
    axs[1].plot(fs, ms, color=LBLUE, lw=0.4)
    axs[1].plot(fs, sm, color=NAVY, lw=2)
    axs[1].set_xscale("log"); axs[1].set_xlim(60, 8000); axs[1].set_ylim(None, ms.max() + 14)
    sel = (f > 60) & (f < 8000)
    axs[1].set_xlabel("frequency (Hz, log scale)"); axs[1].set_ylabel("strength (dB)")
    axs[1].set_title("② Prism universe, whole song: how much of each pure tone, in all 20 s together", loc="left")
    for fx, lab in [(110, "bass\nvoices"), (400, "melody"), (1500, "overtones\n(the 'coat')"), (5000, "consonants,\nbreath")]:
        axs[1].text(fx, m[sel].max() + 13, lab, ha="center", va="top", fontsize=11, color=RUST)
    spec(axs[2], x, title="③ Both at once: many small prisms, one every 12 ms (a spectrogram)")
    axs[2].set_xlabel("time (s)")
    fig.tight_layout()
    save(fig, "09_strip_three_views.png")


def fig_window_tradeoff():
    toy, _ = toy_carol(SR)
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.6), sharey=True)
    for ax, n, lab in zip(axs, [256, 4096, 32768], ["short window (6 ms)\nsharp in time, blurry in pitch",
                                                   "medium window (93 ms)\na fair balance",
                                                   "long window (0.74 s)\nsharp in pitch, blurry in time"]):
        spec(ax, toy, n=n, hop=max(n // 8, 64), fmax=2000, vmin=-60)
        ax.set_title(lab, loc="left", fontsize=12); ax.set_xlabel("time (s)")
    for ax in axs[1:]:
        ax.set_ylabel("")
    fig.suptitle("The prism's one rule: you cannot be sharp in time and in pitch at once (toy carol)",
                 x=0.01, ha="left", fontsize=14, weight="bold")
    fig.tight_layout()
    save(fig, "10_window_tradeoff.png")


def fig_cast_table():
    rows = [
        ("The Bellringer", "Loudness", "how tall the waves are", "every bar scaled by the same amount", RUST),
        ("The Lamplighter", "Pitch", "how tightly the waves are packed", "where the ladder of bars stands\n(every rung multiplied together)", BLUE),
        ("The Tailor", "Timbre (tone colour)", "the shape of one wave", "the pattern of heights on the ladder", GREEN),
        ("The Choir", "Harmony", "a tangled, knotted wave", "several ladders standing at once", PURPLE),
        ("The Night Watchman", "Rhythm, timing", "where notes start and stop", "invisible in the whole-song view.\nHe hides in his Shadow", AMBER),
        ("The Shadow", "Phase", "(no face of its own here)", "each bar's starting position:\nit carries all the timing", NAVY),
        ("Storm & Furnace", "Noise: hiss & hum", "fuzz / a steady wobble", "a flat carpet / a few sharp spikes", GREY),
    ]
    fig, ax = plt.subplots(figsize=(14, 7.6))
    ax.axis("off"); ax.set_xlim(0, 14); ax.set_ylim(0, len(rows) + 1.2)
    heads = ["Character", "Sound factor", "In the sound universe", "In the prism universe"]
    xs = [0.2, 3.2, 5.9, 9.6]
    for x0, h in zip(xs, heads):
        ax.text(x0, len(rows) + 0.6, h, fontsize=13.5, weight="bold")
    for i, (c, fct, s, p, col) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.add_patch(plt.Rectangle((0, y + 0.05), 14, 0.9, color=PAPER if i % 2 == 0 else CREAM))
        ax.add_patch(plt.Rectangle((0, y + 0.05), 0.12, 0.9, color=col))
        ax.text(xs[0], y + 0.5, c, fontsize=13, weight="bold", color=col, va="center")
        ax.text(xs[1], y + 0.5, fct, fontsize=12, va="center")
        ax.text(xs[2], y + 0.5, s, fontsize=12, va="center")
        ax.text(xs[3], y + 0.5, p, fontsize=12, va="center")
    save(fig, "11_cast_table.png")


def two_panel(name, title, time_items, freq_items, tlim_ms=12, fmax=3500, db=False, note_txt=None):
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.2, 1]})
    for y, c, lab in time_items:
        t = np.arange(len(y)) / SR * 1000
        n = int(tlim_ms / 1000 * SR)
        axs[0].plot(t[:n], y[:n], color=c, lw=2, label=lab)
    axs[0].set_xlabel("time (ms)"); axs[0].set_yticks([])
    axs[0].set_title("Sound universe", loc="left")
    axs[0].legend(frameon=False, fontsize=10.5, loc="upper right")
    for y, c, lab in freq_items:
        f, m = mag_db(y) if db else (np.fft.rfftfreq(len(y), 1 / SR), np.abs(np.fft.rfft(y)) * 2 / len(y))
        sel = f < fmax
        axs[1].plot(f[sel], m[sel], color=c, lw=1.8, label=lab)
    axs[1].set_xlabel("frequency (Hz)"); axs[1].set_ylabel("strength (dB)" if db else "strength")
    axs[1].set_title("Prism universe", loc="left")
    if note_txt:
        axs[1].text(0.98, 0.95, note_txt, transform=axs[1].transAxes, ha="right", va="top", fontsize=10.5,
                    bbox=dict(fc=PAPER, ec=SAND))
    fig.suptitle(title, x=0.01, ha="left", fontsize=15, weight="bold")
    fig.tight_layout()
    save(fig, name)


def steady(f0, dur=0.5, amps=None, n=8):
    t = np.arange(int(dur * SR)) / SR
    amps = amps if amps is not None else [1 / k for k in range(1, n + 1)]
    return sum(a * np.sin(2 * np.pi * f0 * k * t) for k, a in enumerate(amps, 1)) * np.hanning(len(t))


def fig_characters():
    f0 = NOTE_HZ["F4"]
    loud, soft = steady(f0), 0.4 * steady(f0)
    mid = len(loud) // 2
    two_panel("12_bellringer_loudness.png", "The Bellringer (loudness): pull harder, every bar grows together",
              [(loud[mid:], RUST, "loud"), (soft[mid:], LBLUE, "soft (×0.4)")],
              [(loud, RUST, "loud"), (soft, LBLUE, "soft (×0.4)")],
              note_txt="same bars, same places;\nonly their height changes")
    low, high = steady(NOTE_HZ["C4"]), steady(NOTE_HZ["A4"] * 1.5)
    two_panel("13_lamplighter_pitch.png", "The Lamplighter (pitch): climb the ladder, and every rung climbs with you",
              [(low[mid:], LBLUE, "C4, 262 Hz"), (high[mid:], BLUE, "E5, 659 Hz")],
              [(low, LBLUE, "C4: rungs every 262 Hz"), (high, BLUE, "E5: rungs every 659 Hz")], fmax=4000,
              note_txt="higher note = the whole ladder\nstretches (multiplied, not slid)")
    pure = steady(f0, amps=[1])
    bright = steady(f0, amps=[1 / k for k in range(1, 13)])
    hollow = steady(f0, amps=[1 / k ** 2 if k % 2 else 0 for k in range(1, 13)])
    two_panel("14_tailor_timbre.png", "The Tailor (timbre): same note, three coats",
              [(pure[mid:], LBLUE, "plain coat: one pure tone"), (bright[mid:], GREEN, "bright coat: all rungs, 1/k"),
               (hollow[mid:] * 1.0, AMBER, "hollow coat: odd rungs only")],
              [(pure, LBLUE, "plain"), (bright, GREEN, "bright"), (hollow, AMBER, "hollow")], fmax=4500,
              note_txt="same ladder position (pitch),\ndifferent pattern of heights")
    chord = [steady(NOTE_HZ[n], n=5) for n in ["F4", "A4"]] + [steady(523.25, n=5)]
    tot = sum(chord)
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.2, 1]})
    n = int(0.012 * SR)
    t = np.arange(n) / SR * 1000
    axs[0].plot(t, tot[mid:mid + n], color=PURPLE, lw=2)
    axs[0].set_title("Sound universe: one knotted wave", loc="left"); axs[0].set_yticks([]); axs[0].set_xlabel("time (ms)")
    for y, c, lab in zip(chord, [BLUE, GREEN, AMBER], ["F (349 Hz)", "A (440 Hz)", "C (523 Hz)"]):
        f = np.fft.rfftfreq(len(y), 1 / SR); m = np.abs(np.fft.rfft(y)) * 2 / len(y)
        sel = f < 3000
        axs[1].plot(f[sel], m[sel], color=c, lw=1.8, label=lab)
    axs[1].legend(frameon=False); axs[1].set_xlabel("frequency (Hz)")
    axs[1].set_title("Prism universe: three ladders, untangled", loc="left")
    fig.suptitle("The Choir (harmony): an F-major chord", x=0.01, ha="left", fontsize=15, weight="bold")
    fig.tight_layout(); save(fig, "15_choir_harmony.png")


def fig_watchman():
    toy, sched = toy_carol(SR)
    # same notes, different order: play the phrase backwards note-by-note
    parts = [note(NOTE_HZ[nm], b * BEAT, SR) for nm, b in MELODY[::-1]]
    alt = np.concatenate([np.zeros(int(0.25 * SR))] + parts + [np.zeros(int(0.4 * SR))])
    alt = 0.3 * alt / np.abs(alt).max()
    n = min(len(toy), len(alt)); toy, alt = toy[:n], alt[:n]
    fig, axs = plt.subplots(2, 2, figsize=(13, 7.5))
    for ax, y, c, lab in [(axs[0, 0], toy, NAVY, "the phrase as written"), (axs[1, 0], alt, AMBER, "the same notes, order reversed")]:
        spec(ax, y, fmax=2500, vmin=-60, title=lab)
    axs[1, 0].set_xlabel("time (s)")
    f, a = mag_db(toy); _, b = mag_db(alt)
    sel = (f > 150) & (f < 2500)
    axs[0, 1].plot(f[sel], smooth(a[sel], 30), color=NAVY, lw=1.6, label="as written")
    axs[0, 1].plot(f[sel], smooth(b[sel], 30), color=AMBER, lw=1.2, ls="--", label="reversed order")
    axs[0, 1].set_title("Whole-song prism: magnitudes nearly the same", loc="left"); axs[0, 1].legend(frameon=False)
    axs[0, 1].set_ylabel("strength (dB)")
    X, Y = np.fft.rfft(toy), np.fft.rfft(alt)
    k = np.where((f > 400) & (f < 404))[0]
    axs[1, 1].plot(f[k], np.angle(X[k]), "o-", color=NAVY, ms=3, label="as written")
    axs[1, 1].plot(f[k], np.angle(Y[k]), "o-", color=AMBER, ms=3, label="reversed order")
    axs[1, 1].set_title("...but the Shadow (phase) is completely different", loc="left")
    axs[1, 1].set_xlabel("frequency (Hz), zoom 400–404"); axs[1, 1].set_ylabel("phase (radians)")
    axs[1, 1].legend(frameon=False, fontsize=10)
    fig.suptitle("The Night Watchman (rhythm) vanishes in the whole-song prism. He lives on as phase.",
                 x=0.01, ha="left", fontsize=14.5, weight="bold")
    fig.tight_layout(); save(fig, "16_watchman_and_shadow.png")


def fig_noise():
    rng = np.random.default_rng(0)
    hiss = 0.2 * rng.normal(size=SR)
    t = np.arange(SR) / SR
    hum = 0.5 * np.sin(2 * np.pi * 60 * t) + 0.3 * np.sin(2 * np.pi * 120 * t) + 0.2 * np.sin(2 * np.pi * 180 * t)
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.2, 1]})
    n = int(0.05 * SR)
    axs[0].plot(t[:n] * 1000, hiss[:n], color=GREY, lw=0.8, label="Storm (hiss)")
    axs[0].plot(t[:n] * 1000, hum[:n] + 1.5, color=RUST, lw=2, label="Furnace (60 Hz hum)")
    axs[0].set_yticks([]); axs[0].set_xlabel("time (ms)"); axs[0].legend(frameon=False, loc="upper right")
    axs[0].set_title("Sound universe", loc="left")
    f, a = mag_db(hiss); _, b = mag_db(hum)
    sel = (f > 20) & (f < 2000)
    axs[1].plot(f[sel], a[sel], color=GREY, lw=0.5, label="hiss: a flat carpet")
    axs[1].plot(f[sel], b[sel], color=RUST, lw=1.5, label="hum: three spikes")
    axs[1].set_ylim(-120, 0); axs[1].set_xscale("log"); axs[1].set_xlabel("frequency (Hz, log)"); axs[1].set_ylabel("dB")
    axs[1].legend(frameon=False, loc="lower left", fontsize=10.5)
    axs[1].set_title("Prism universe", loc="left")
    fig.suptitle("The Storm and the Furnace (noise): one is everywhere, one is in exactly three places",
                 x=0.01, ha="left", fontsize=14.5, weight="bold")
    fig.tight_layout(); save(fig, "17_storm_and_furnace.png")


# ---------------------------- experiments ------------------------------------
def fig_gain(x):
    y = edits.gain(x, 0.5)
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.4))
    t = np.arange(len(x)) / SR
    axs[0].plot(t, x, color=LBLUE, lw=0.3, label="original"); axs[0].plot(t, y, color=RUST, lw=0.3, label="every bar × 0.5")
    axs[0].set_xlim(0, 20); axs[0].set_xlabel("time (s)"); axs[0].legend(frameon=False, loc="upper right")
    axs[0].set_title("Sound: the same song, half as tall", loc="left")
    f, a = mag_db(x); _, b = mag_db(y)
    fs, _, sa = smooth_db(f, a, 60, 8000); _, _, sb = smooth_db(f, b, 60, 8000)
    axs[1].plot(fs, sa, color=NAVY, lw=2, label="original")
    axs[1].plot(fs, sb, color=RUST, lw=2, label="× 0.5")
    axs[1].set_xscale("log"); axs[1].set_xlabel("frequency (Hz, log)"); axs[1].set_ylabel("dB")
    i3 = np.searchsorted(fs, 300)
    axs[1].annotate("every bar 6.02 dB lower", (300, sb[i3]), (700, sb[i3] - 25),
                    arrowprops=dict(arrowstyle="->"), fontsize=11)
    axs[1].legend(frameon=False); axs[1].set_title("Prism: the whole curve slides down", loc="left")
    fig.tight_layout(); save(fig, "18_p1_bellringer_edit.png")


def fig_filters(x, ph, res):
    lp, hp = edits.lowpass(x, SR, 1000), edits.highpass(x, SR, 300)
    b = res["base"]["brightness_hz"]
    fig, axs = plt.subplots(3, 1, figsize=(13, 10.5), sharex=True)
    spec(axs[0], x, title=f"original  (brightness {b:.0f} Hz)")
    e = res["edits"]["p02_lowpass_1000"]
    spec(axs[1], lp, title=f"every bar above 1,000 Hz deleted  (brightness {e['brightness_hz']:.0f} Hz, "
                          f"{(e['brightness_hz']/b-1)*100:+.0f}%; melody by chroma: {ph['chroma']['p02_lowpass_1000']['semitones']:+d} semitones)")
    e = res["edits"]["p03_highpass_300"]
    spec(axs[2], hp, title=f"every bar below 300 Hz deleted  (brightness {e['brightness_hz']:.0f} Hz, "
                          f"{(e['brightness_hz']/b-1)*100:+.0f}%; melody by chroma: {ph['chroma']['p03_highpass_300']['semitones']:+d} semitones)")
    axs[1].axhline(1000, color=RUST, lw=1.5, ls="--"); axs[2].axhline(300, color=RUST, lw=1.5, ls="--")
    axs[2].set_xlabel("time (s)")
    fig.tight_layout(); save(fig, "19_p2_p3_filters.png")


def fig_missing_fundamental(res):
    toy, sched = toy_carol(SR)
    nf = edits.remove_fundamental_schedule(toy, SR, sched)
    p0, p1 = ears.frame_pitch(toy, SR), ears.frame_pitch(nf, SR)
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1, 1.4]})
    s, e, f0 = sched[3]
    a, bb = int(s * SR), int(e * SR)
    for y, c, lab, lw in [(toy, NAVY, "original note", 2.2), (nf, RUST, "first rung deleted", 1.6)]:
        seg = y[a:bb]
        f = np.fft.rfftfreq(len(seg), 1 / SR); m = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) * 4 / len(seg)
        sel = f < 3200
        axs[0].plot(f[sel], m[sel], color=c, lw=lw, label=lab)
    axs[0].annotate("349 Hz: gone", (349, 0.002), (700, 0.06), arrowprops=dict(arrowstyle="->", color=RUST), color=RUST)
    axs[0].legend(frameon=False); axs[0].set_xlabel("frequency (Hz)"); axs[0].set_title("Prism: the bottom rung removed", loc="left")
    tt = np.arange(len(p0)) * 512 / SR
    axs[1].plot(tt, p0, "o", color=NAVY, ms=5, label="pitch heard in original")
    axs[1].plot(tt, p1, ".", color=RUST, ms=4, label="pitch heard with no fundamental")
    axs[1].set_ylim(200, 520); axs[1].set_xlabel("time (s)"); axs[1].set_ylabel("measured pitch (Hz)")
    axs[1].legend(frameon=False, loc="lower right")
    axs[1].set_title(f"Sound: the melody is still there ({res['toy']['p04_frames_same_pitch']*100:.1f}% of frames identical)", loc="left")
    fig.suptitle("The Lamplighter doesn't need the bottom rung: the 'missing fundamental'", x=0.01, ha="left", fontsize=14.5, weight="bold")
    fig.tight_layout(); save(fig, "20_p4_missing_fundamental.png")


def fig_pitch_two_ways(x, res):
    rl, pv = edits.relabel(x, R), edits.pitch_shift(x, SR, R)
    fig, axs = plt.subplots(3, 1, figsize=(13, 10.5), sharex=True)
    spec(axs[0], x, fmax=2000, title="original (20.0 s)", t_max=20)
    spec(axs[1], rl, fmax=2000, title=f"'relabel' the bars: +2 semitones, but the song ends at {len(rl)/SR:.1f} s (faster)", t_max=20)
    spec(axs[2], pv, fmax=2000, title=f"many small prisms (phase vocoder): +2 semitones, still {len(pv)/SR:.1f} s", t_max=20)
    for ax in axs:
        ax.axvline(len(rl) / SR, color=RUST, lw=1, ls=":")
    axs[2].set_xlabel("time (s)")
    fig.tight_layout(); save(fig, "21_p5_p6_pitch_two_ways.png")


def fig_slide_vs_multiply(res):
    f0 = NOTE_HZ["F4"]
    base = steady(f0, dur=1.0)
    mult = edits.relabel(np.tile(base, 2), R)[:len(base)]
    slide = edits.shift_hz(base, SR, 100)
    fig, axs = plt.subplots(3, 1, figsize=(13, 8.5), sharex=True)
    for ax, y, c, lab, step, start in [(axs[0], base, NAVY, "original: rungs at 1×, 2×, 3× ... 349 Hz", f0, f0),
                                        (axs[1], mult, GREEN, "multiply by 1.1225 (+2 semitones): still 1×, 2×, 3× ... of 392 Hz", f0 * R, f0 * R),
                                        (axs[2], slide, RUST, "slide by +100 Hz: 449, 798, 1147 ... no longer whole-number multiples", f0, f0 + 100)]:
        f = np.fft.rfftfreq(len(y), 1 / SR); m = np.abs(np.fft.rfft(y)) * 2 / len(y)
        sel = f < 3200
        ax.plot(f[sel], m[sel], color=c, lw=1.8)
        lowest = start
        for k in range(1, 9):
            ax.axvline(lowest * k, color=GREY, lw=0.8, ls=":")
        ax.set_title(lab, loc="left", fontsize=12.5)
        ax.set_yticks([])
    axs[2].text(2350, 0.25, "dotted lines: whole-number\nmultiples of the lowest bar", fontsize=10.5, color=GREY)
    axs[2].set_xlabel("frequency (Hz)")
    t = res["toy"]
    fig.suptitle(f"Climb by multiplying, never by adding (toy carol harmonicity {t['harmonicity_original']:.2f} → "
                 f"{t['harmonicity_shift100']:.2f} after the slide)", x=0.01, ha="left", fontsize=14, weight="bold")
    fig.tight_layout(); save(fig, "22_p7_slide_vs_multiply.png")


def fig_scramble(x, res):
    y = edits.scramble_phase(x, 0)
    fig, axs = plt.subplots(3, 1, figsize=(13, 9.5))
    t = np.arange(len(x)) / SR
    axs[0].plot(t, x, color=NAVY, lw=0.3, label="original")
    axs[0].plot(t, y - 1.6, color=RUST, lw=0.3, label="phases scrambled")
    axs[0].set_yticks([]); axs[0].set_xlim(0, 20); axs[0].legend(frameon=False, loc="upper right", ncol=2)
    axs[0].set_title("Sound: the shape of the song in time is gone", loc="left")
    f, a = mag_db(x); _, b = mag_db(y)
    fs, _, sa = smooth_db(f, a, 60, 8000); _, _, sb = smooth_db(f, b, 60, 8000)
    axs[1].plot(fs, sa, color=NAVY, lw=3, label="original")
    axs[1].plot(fs, sb, color=RUST, lw=1.4, ls="--", label="scrambled")
    axs[1].set_xscale("log"); axs[1].legend(frameon=False); axs[1].set_ylabel("dB")
    axs[1].set_title("Prism magnitudes: identical, line on line (difference = 0)", loc="left")
    oa, ob = ears.onset_envelope(x, SR), ears.onset_envelope(y, SR)
    to = np.arange(len(oa)) * 512 / SR
    axs[2].plot(to, oa / oa.max(), color=NAVY, lw=1.2, label="original note onsets")
    axs[2].plot(to, ob / oa.max() - 1.1, color=RUST, lw=1.2, label="scrambled")
    axs[2].set_yticks([]); axs[2].set_xlabel("time (s)"); axs[2].legend(frameon=False, loc="upper right", ncol=2)
    axs[2].set_title(f"Rhythm match {res['edits']['p08_scramble_phase']['rhythm_match']:.2f}: every note start dissolved", loc="left")
    fig.tight_layout(); save(fig, "23_p8_phase_scramble.png")


def fig_phase_tricks(x, res):
    d, c = edits.delay(x, SR, 1.0), edits.conjugate(x)
    fig, axs = plt.subplots(3, 1, figsize=(13, 7), sharex=True)
    t = np.arange(len(x)) / SR
    for ax, y, col, lab in [(axs[0], x, NAVY, "original"),
                            (axs[1], d, BLUE, "every phase twisted in proportion to its frequency → the song starts 1.000 s later (the end wraps to the front)"),
                            (axs[2], c, RUST, "every phase's sign flipped (complex conjugate) → the song plays backwards")]:
        ax.plot(t, y, color=col, lw=0.3); ax.set_yticks([]); ax.set_title(lab, loc="left", fontsize=12)
    axs[2].set_xlabel("time (s)"); axs[0].set_xlim(0, 20)
    fig.suptitle("Two Shadow tricks: magnitudes untouched in both", x=0.01, ha="left", fontsize=14.5, weight="bold")
    fig.tight_layout(); save(fig, "24_p9_p10_shadow_tricks.png")


def fig_hum(x, res, ph):
    xh = edits.add_hum(x, SR)
    yn = edits.notch(xh, SR, [60, 120, 180], 1.0)
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
    f, a = mag_db(xh); _, b = mag_db(yn); _, c = mag_db(x)
    sel = (f > 30) & (f < 260)
    axs[0].plot(f[sel], a[sel], color=RUST, lw=0.6, label="carol + hum")
    axs[0].plot(f[sel], b[sel] - 0.0, color=NAVY, lw=0.6, label="after deleting 3 × 41 bars")
    axs[0].set_xlabel("frequency (Hz)"); axs[0].set_ylabel("dB"); axs[0].legend(frameon=False, loc="upper right")
    axs[0].set_title("Prism: the Furnace is three spikes", loc="left")
    e = res["edits"]["p11b_hum_notched"]
    vals = [e["snr_with_hum_db"], e["snr_after_notch_db"], ph["p11_snr_notch_on_clean_db"]]
    labs = ["with hum", "hum notched out", "notch on the clean\ncarol (no hum at all)"]
    axs[1].bar(labs, vals, color=[RUST, NAVY, GREY])
    axs[1].axhline(30, color=AMBER, ls="--", lw=1.5); axs[1].text(2.45, 30.6, "predicted ≥ 30 dB", ha="right", color=AMBER, fontsize=10.5)
    for i, v in enumerate(vals):
        axs[1].text(i, v + 0.6, f"{v:.1f} dB", ha="center", fontsize=12, weight="bold")
    axs[1].set_ylabel("signal-to-noise vs clean (dB)"); axs[1].set_ylim(0, 36)
    axs[1].set_title("Sound: hum gone; the 0.8 dB miss is carol\nthat lived at 60/120/180 Hz", loc="left", fontsize=12.5)
    fig.tight_layout(); save(fig, "25_p11_furnace.png")


def fig_keep(x, res):
    a, b = edits.keep_strongest(x, SR, .05), edits.keep_strongest(x, SR, .005)
    fig, axs = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
    spec(axs[0], x, title="all coefficients (100%)")
    ea, eb = res["edits"]["p12a_keep5pct"], res["edits"]["p12b_keep0p5pct"]
    spec(axs[1], a, title=f"strongest 5% kept (rhythm match {ea['rhythm_match']:.2f})")
    spec(axs[2], b, title=f"strongest 0.5% kept (rhythm match {eb['rhythm_match']:.2f})")
    axs[2].set_xlabel("time (s)")
    fig.tight_layout(); save(fig, "26_p12_keep_strongest.png")


def fig_scorecard(res, ph):
    notes = {
        "P2": "brightness fell 33%, not ≥40%; pitch ear fooled (chroma: melody unchanged)",
        "P3": "pitch ear fooled by the missing bass (chroma: melody unchanged)",
        "P7": f"shape match fell as predicted, but toy harmonicity {res['toy']['harmonicity_shift100']:.2f}, not < 0.5",
        "P11": "29.2 dB, not 30: the notch also deleted carol at those frequencies",
        "P12": "0.5% version: pitch ear read +0.3 st, not 0 (chroma: 0)",
    }
    rows = res["scorecard"]
    fig, ax = plt.subplots(figsize=(14, 0.62 * len(rows) + 1.6))
    ax.axis("off"); ax.set_xlim(0, 14); ax.set_ylim(0, len(rows) + 1.3)
    held = sum(r[1] == "held" for r in rows)
    ax.text(0.1, len(rows) + 0.75, f"Scorecard: {held} of {len(rows)} pre-registered predictions held", fontsize=16, weight="bold")
    for i, (p, h, m) in enumerate(rows):
        y = len(rows) - 1 - i
        ok = h == "held"
        ax.add_patch(plt.Rectangle((0, y + 0.06), 14, 0.88, color=PAPER if i % 2 == 0 else CREAM))
        ax.text(0.1, y + 0.5, p, fontsize=11.5, weight="bold", va="center")
        ax.text(4.3, y + 0.5, "held" if ok else "failed", fontsize=11.5, weight="bold",
                color=GREEN if ok else RUST, va="center")
        key = p.split()[0]
        txt = m if ok else notes.get(key, m)
        ax.text(5.3, y + 0.5, txt, fontsize=10.5, va="center")
    save(fig, "27_scorecard.png")


def fig_travel_rules():
    rules = [
        ("Multiply every bar by g", "the whole song gets louder or softer, nothing else changes", RUST),
        ("Turn a group of bars up, down or off", "the tone colour changes; the melody survives (even without its bottom rung)", GREEN),
        ("Stretch the ladder (multiply frequencies)", "pitch moves, harmony stays sweet (relabelling also speeds it up)", BLUE),
        ("Slide the ladder (add Hz)", "overtones stop being whole-number multiples: a metallic, out-of-key sound", BLUE),
        ("Randomise every phase", "same colour and loudness, but every note start dissolves into a wash", NAVY),
        ("Twist phases in proportion to frequency", "the song moves later in time (the end wraps to the front)", NAVY),
        ("Flip the sign of every phase", "the song plays backwards", NAVY),
        ("Delete a few narrow spikes", "a steady hum vanishes; the song barely notices", GREY),
        ("Keep only the strongest 5% (small prisms)", "you still recognise the carol: the idea behind compression", PURPLE),
    ]
    fig, ax = plt.subplots(figsize=(14, 0.78 * len(rules) + 1.6))
    ax.axis("off"); ax.set_xlim(0, 14); ax.set_ylim(0, len(rules) + 1.4)
    ax.text(0.1, len(rules) + 0.85, "Rules of travel between the two universes", fontsize=17, weight="bold")
    ax.text(0.3, len(rules) + 0.25, "Do this in the prism universe ...", fontsize=12.5, color=BLUE, weight="bold")
    ax.text(6.4, len(rules) + 0.25, "... and this happens in the sound universe", fontsize=12.5, color=BLUE, weight="bold")
    for i, (a, b, c) in enumerate(rules):
        y = len(rules) - 1 - i
        ax.add_patch(plt.Rectangle((0, y + 0.06), 14, 0.88, color=PAPER if i % 2 == 0 else CREAM))
        ax.add_patch(plt.Rectangle((0, y + 0.06), 0.12, 0.88, color=c))
        ax.text(0.3, y + 0.5, a, fontsize=12, weight="bold", va="center", color=c)
        ax.text(5.75, y + 0.5, "→", fontsize=16, va="center")
        ax.text(6.4, y + 0.5, b, fontsize=11.5, va="center")
    save(fig, "29_travel_rules.png")


def main():
    x = audio_io.load(ROOT / "audio" / "strip" / "carol_strip.wav", SR).astype(np.float64)
    res = json.loads((ROOT / "results" / "results.json").read_text())
    ph = json.loads((ROOT / "results" / "post_hoc.json").read_text())
    bench = json.loads((ROOT / "results" / "bench_fft.json").read_text())
    fig_two_universes(); fig_sound_is_numbers(x); fig_pure_tones(); fig_tuning_fork()
    fig_butterfly(); fig_cost(bench); fig_strip_views(x); fig_window_tradeoff(); fig_cast_table()
    fig_characters(); fig_watchman(); fig_noise()
    fig_gain(x); fig_filters(x, ph, res); fig_missing_fundamental(res); fig_pitch_two_ways(x, res)
    fig_slide_vs_multiply(res); fig_scramble(x, res); fig_phase_tricks(x, res); fig_hum(x, res, ph)
    fig_keep(x, res); fig_scorecard(res, ph); fig_travel_rules()


if __name__ == "__main__":
    main()
