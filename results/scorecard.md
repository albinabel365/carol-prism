# Scorecard: 7 of 12 predictions held

| Prediction | Result | Measured |
|---|---|---|
| P1 gain x0.5 | held | loudness -6.02 dB, brightness -0.00%, rhythm 0.998, pitch +0.0 |
| P2 delete > 1 kHz | FAILED | brightness -32.7%, pitch -3.8, rhythm 0.84, loudness -0.92 dB |
| P3 delete < 300 Hz | FAILED | pitch +6.0, brightness +13.6%, loudness -0.74 dB |
| P4 toy: no fundamental | held | 99.8% of 556 frames same pitch; fundamental amplitude left 0.0% |
| P5 relabel x1.1225 | held | pitch +2.0 st, duration 17.82 s (from 20.00) |
| P6 phase vocoder x1.1225 | held | pitch +2.0 st, duration 20.00 s, rhythm 0.94, shape 0.997 |
| P7 slide +100 Hz | FAILED | shape 0.722 vs 0.997 (P6); toy harmonicity 0.89 -> 0.64 |
| P8 scramble phase | held | loudness +0.000 dB, brightness +0.00%, rhythm 0.029 |
| P9 phase twist = delay | held | lag 1.0000 s, magnitude diff 4.6e-16 |
| P10 conjugate = reverse | held | corr 1.000000 |
| P11 hum notch | FAILED | SNR 9.2 dB -> 29.2 dB |
| P12 keep strongest 5% / 0.5% | FAILED | 5%: rhythm 0.98, shape 0.980; 0.5%: rhythm 0.83, shape 0.944, pitch +0.3 |
