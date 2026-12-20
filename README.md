# The Carol and the Prism

Code, audio and figures for the article *The Carol and the Prism: What the Fast Fourier Transform Does to a Christmas Song*.

A 20-second strip of a public-domain carol is split into its pure tones with the FFT
(the "prism universe"), edited there, brought back with the inverse FFT (the "sound
universe"), and measured. Twelve predictions were committed to git **before** any edit
was run ([PROTOCOL.md](PROTOCOL.md)). **7 of 12 held**; the failures are reported in
[results/scorecard.md](results/scorecard.md) and explained in the article.

## The take-away tool

**[Open the Carol Prism Workshop](https://albinabel365.github.io/carol-prism/tool/)**. It runs in
your browser and uploads nothing. Load the carol, the toy carol or your own audio file,
move the sliders (one group per "character": loudness, tone colour, pitch, phase, hum,
compression), press *Apply*, then play the original and the edited version and compare.
Presets reproduce the 12 experiments.

![The tool](diagrams/28_tool_screenshot.png)

To run it locally, serve the repository folder (the browser blocks the carol fetch from `file://`):

```
python -m http.server 8000
# then open http://localhost:8000/tool/
```

## Reproduce everything

```
pip install -r requirements.txt
python scripts/make_strip.py     # downloads the carol from Wikimedia Commons, cuts the strip
python scripts/run_edits.py      # 12 edits, measurements, scorecard, blind listening set
python scripts/post_hoc.py       # post-hoc checks (labelled as such)
python scripts/bench_fft.py      # slow DFT vs hand-written FFT vs numpy
python scripts/figures.py        # all diagrams
python -m pytest -q tests        # the hand-written FFT equals numpy's, edits are exact
```

Takes about 5 minutes on a laptop (CPU only). The slow-DFT benchmark at 2,048 samples takes about 40 s on its own.

## What's where

| Path | What |
|---|---|
| `carol_lab/fourier.py` | slow DFT and recursive FFT, written by hand for teaching |
| `carol_lab/edits.py` | every edit made in the frequency universe (whole-song FFT and short-window STFT) |
| `carol_lab/ears.py` | the measurements made back in the time universe |
| `carol_lab/toy.py` | the synthesised toy carol (first phrase of the melody) |
| `audio/strip/` | the 20 s strip (WAV and MP3) |
| `audio/edits/` | every edited version, named by prediction |
| `audio/listening/` | the same files under blind codes L01–L15 (key in `results/listening_key.json`; don't peek before listening) |
| `results/` | measurements, scorecard, post-hoc checks, benchmark; `run1_*` is the first run before a click bug in the toy synth was fixed (same verdicts) |
| `tool/index.html` | the browser tool (single file, no dependencies) |
| `diagrams/` | figures used in the article |

## Source audio and licence

- **Carol:** "O Tannenbaum", performed by the U.S. Army Band "Pershing's Own" (chorus).
  [Wikimedia Commons: File:U.S._Army_Band_-_O_Tannenbaum.ogg](https://commons.wikimedia.org/wiki/File:U.S._Army_Band_-_O_Tannenbaum.ogg),
  marked **public domain** (a work of U.S. federal employees on official duty; the 1824 melody is long out of copyright).
  Downloaded file SHA-256: `9ee88fd83bd95c91a5904078e1151c5da6ff3cb429fe0b9c4edd0ccdf88eb520`.
- **Code:** MIT licence (see `LICENSE`).

## Primary sources

- J. W. Cooley and J. W. Tukey (1965), *An algorithm for the machine calculation of complex Fourier series*, Mathematics of Computation 19. [doi:10.1090/S0025-5718-1965-0178586-1](https://doi.org/10.1090/S0025-5718-1965-0178586-1)
- M. T. Heideman, D. H. Johnson and C. S. Burrus (1984), *Gauss and the history of the fast Fourier transform*, IEEE ASSP Magazine. [doi:10.1109/MASSP.1984.1162257](https://doi.org/10.1109/MASSP.1984.1162257)
- J. Fourier (1822), *Théorie analytique de la chaleur*. [archive.org](https://archive.org/details/thorieanalytiq00four)
- J. L. Flanagan and R. M. Golden (1966), *Phase Vocoder*, Bell System Technical Journal. [doi:10.1002/j.1538-7305.1966.tb01706.x](https://doi.org/10.1002/j.1538-7305.1966.tb01706.x)
- F. J. Harris (1978), *On the use of windows for harmonic analysis with the discrete Fourier transform*, Proc. IEEE. [doi:10.1109/PROC.1978.10837](https://doi.org/10.1109/PROC.1978.10837)
- J. O. Smith III, *Mathematics of the Discrete Fourier Transform* (free online book). [ccrma.stanford.edu/~jos/mdft](https://ccrma.stanford.edu/~jos/mdft/)
