"""Load any audio file (ogg, mp3, wav...) and save wav / mp3. Uses PyAV (bundled ffmpeg)."""
import numpy as np
import av
from scipy.io import wavfile


def load(path, sr=44100, mono=True):
    """Decode a file to float32 in [-1, 1], resampled to `sr`, mixed to mono."""
    layout = "mono" if mono else "stereo"
    res = av.AudioResampler(format="flt", layout=layout, rate=sr)
    chunks = []
    with av.open(str(path)) as c:
        for frame in c.decode(c.streams.audio[0]):
            for f in res.resample(frame):
                chunks.append(f.to_ndarray())
        for f in res.resample(None):
            chunks.append(f.to_ndarray())
    x = np.concatenate(chunks, axis=1)
    return (x[0] if mono else x).astype(np.float32)


def _clip16(x):
    return (np.clip(x, -1, 1) * 32767).astype(np.int16)


def save_wav(path, x, sr=44100):
    wavfile.write(str(path), sr, _clip16(x))


def save_mp3(path, x, sr=44100, bitrate=192_000):
    """Encode mono float audio to MP3 with libmp3lame."""
    x = np.clip(np.asarray(x, dtype=np.float32), -1, 1)
    with av.open(str(path), "w", format="mp3") as c:
        st = c.add_stream("libmp3lame", rate=sr)
        st.bit_rate = bitrate
        st.layout = "mono"
        fs = st.codec_context.frame_size or 1152
        for i in range(0, len(x), fs):
            block = x[i:i + fs]
            fr = av.AudioFrame.from_ndarray(block[None, :], format="flt", layout="mono")
            fr.sample_rate = sr
            for p in st.encode(fr):
                c.mux(p)
        for p in st.encode(None):
            c.mux(p)


def fade(x, sr=44100, ms=20):
    n = int(sr * ms / 1000)
    w = np.ones_like(x)
    ramp = np.linspace(0, 1, n)
    w[:n] = ramp
    w[-n:] = ramp[::-1]
    return x * w


def normalise_peak(x, peak=0.89):
    m = np.max(np.abs(x))
    return x * (peak / m) if m > 0 else x
