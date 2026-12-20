# Protocol: Two Universes of a Carol (pre-registered)

Written **before** any edit was run on the carol. Committed to git first, so the
commit history shows the predictions came before the results.

## Material

- **Source:** "O Tannenbaum", U.S. Army Band "Pershing's Own" (chorus).
  Wikimedia Commons, `File:U.S._Army_Band_-_O_Tannenbaum.ogg`, marked
  **Public domain** (work of U.S. federal employees on official duty; the 1824
  melody is long out of copyright).
- **Strip:** 0.5 s to 20.5 s of the recording (first verse, which ends at a
  natural pause), mixed to mono, 44.1 kHz, 20 ms fade in and out.
- **Toy carol:** the first phrase of the same melody, synthesised by us
  (8 harmonics per note, simple envelope). It isolates characters that are hard
  to separate in a real choir.

## The "ears" (sound-universe measurements)

Every edit happens in the frequency universe (on FFT coefficients) and is then
brought back with the inverse FFT. We judge the result in the sound universe
with these measurements, compared with the unedited strip:

| Ear | What it measures | How |
|---|---|---|
| Loudness | how loud | RMS level in dB |
| Brightness | how bright or dull | spectral centroid (Hz), whole clip |
| Pitch shift | how much higher or lower | best log-frequency alignment of the average spectrum, in semitones |
| Shape match | is it the same sound, just moved? | correlation at that best alignment (1 = identical shape) |
| Rhythm match | are the notes still where they were? | correlation of onset envelopes (spectral flux) |
| Duration | how long | seconds |

## Predictions (P1 to P12)

| # | Edit (in the frequency universe) | Predicted change (in the sound universe) |
|---|---|---|
| P1 | Multiply every coefficient by 0.5 | Loudness −6.02 dB (±0.05). Brightness within 0.5%. Rhythm match ≥ 0.99. Pitch shift 0. |
| P2 | Delete every coefficient above 1,000 Hz | Brightness drops by ≥ 40%. Pitch shift 0. Rhythm match ≥ 0.6. Loudness drops by < 3 dB. |
| P3 | Delete every coefficient below 300 Hz | Pitch shift 0 (the melody survives). Brightness rises. Loudness drops by < 6 dB. |
| P4 | Toy carol: delete the fundamental (1st harmonic) of every note | Frame-by-frame pitch from autocorrelation unchanged for ≥ 90% of note frames (the "missing fundamental"). |
| P5 | Relabel: keep every coefficient but play them back as a clip 1.1225× shorter | Pitch +2.0 semitones (±0.2) **and** duration ÷ 1.1225 (tempo speeds up too). |
| P6 | Phase-vocoder pitch shift ×1.1225 (short-window FFTs) | Pitch +2.0 semitones (±0.2), duration unchanged (±1%), rhythm match ≥ 0.6. |
| P7 | Slide every coefficient up by +100 Hz (add, not multiply) | Shape match lower than in P6 (overtones stop being whole-number multiples). Toy carol: harmonicity drops below 0.5. |
| P8 | Keep magnitudes, replace every phase with a random one | Loudness within 0.1 dB and brightness within 1% (magnitudes untouched), but rhythm match < 0.2. |
| P9 | Multiply coefficient k by e^(−2πi·k·d/N), d = 1 s | The whole clip moves 1.000 s later (circularly). Magnitude spectrum identical to 1e-9. |
| P10 | Replace every coefficient by its complex conjugate | The clip plays backwards: correlation with the reversed clip ≥ 0.999. |
| P11 | Add a 60 Hz mains hum (60/120/180 Hz) in time, then delete those bins (±1 Hz) in frequency | Signal-to-noise ratio versus the clean strip rises from < 10 dB with hum to ≥ 30 dB after the notch. |
| P12 | Short-window FFTs, keep only the strongest 5% of coefficients (and 0.5%) | 5%: rhythm match ≥ 0.8 and shape match ≥ 0.95. 0.5%: clearly worse on both, but pitch shift still 0. |

## Listening check

The author cannot judge every change by ear alone. The edited MP3s go to a human
listener **without** the predictions, who writes down what they hear. Their
notes are reported next to the numbers, including any disagreement.

## Reporting rule

Every prediction is reported as held or failed, with the measured number.
Failures are not removed or quietly re-defined.
