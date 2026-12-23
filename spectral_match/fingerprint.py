"""Deterministic STFT peaks and 3-component landmark vectors."""
from dataclasses import dataclass
from pathlib import Path
import subprocess
import numpy as np
from scipy.ndimage import maximum_filter

RATE = 11025
FFT = 1024
HOP = 256
# Scale each axis by the tolerated jitter (frequency bins, frequency bins, frames).
SCALE = np.array([1.5, 1.5, 2.0], dtype=np.float32)
COLLECTION = "spectral_landmarks_v1"

@dataclass(frozen=True)
class Landmarks:
    vectors: np.ndarray
    frames: np.ndarray

def read_audio(path: str | Path) -> np.ndarray:
    """Decode any FFmpeg-supported audio to mono floating point PCM."""
    try:
        p = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
                            "-vn", "-ac", "1", "-ar", str(RATE),
                            "-f", "f32le", "-"], check=True, capture_output=True)
    except FileNotFoundError as e:
        raise RuntimeError("Install FFmpeg and put it on PATH.") from e
    except subprocess.CalledProcessError as e:
        raise ValueError(e.stderr.decode(errors="replace")) from e
    return np.frombuffer(p.stdout, dtype="<f4")

def fingerprint(x: np.ndarray) -> Landmarks:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        raise ValueError("Expected finite mono PCM at 11025 Hz.")
    empty = Landmarks(np.empty((0,3), np.float32), np.empty(0, np.int32))
    if len(x) < FFT or np.max(np.abs(x)) < 1e-7:
        return empty
    frames = np.lib.stride_tricks.sliding_window_view(x, FFT)[::HOP]
    power = np.abs(np.fft.rfft(frames * np.hanning(FFT), axis=1))
    db = 20*np.log10(np.maximum(power, 1e-8))
    # Two-dimensional local maxima. Restrict bandwidth and energy floor.
    maxima = db == maximum_filter(db, size=(7, 7), mode="constant", cval=-np.inf)
    maxima &= db >= np.max(db) - 35
    maxima[:, :8] = False
    maxima[:, 420:] = False
    times, freqs = np.where(maxima)
    # Keep strongest peaks in half-second blocks; preserve sparse landmarks.
    peaks = []
    for block in np.unique(times // 22):
        idx = np.flatnonzero(times // 22 == block)
        idx = idx[np.argsort(-db[times[idx], freqs[idx]], kind="stable")[:18]]
        peaks.extend((int(times[i]), int(freqs[i])) for i in idx)
    peaks.sort()
    if not peaks:
        return empty
    t = np.array([p[0] for p in peaks])
    f = np.array([p[1] for p in peaks])
    vectors, anchors = [], []
    for i, (ti, fi) in enumerate(peaks):
        # Time-ordered targets 0.093 to 1.21 seconds after anchor.
        lo, hi = np.searchsorted(t, [ti+4, ti+53])
        # Pair only first eight targets, reducing index size.
        for j in range(lo, min(hi, lo+8)):
            vectors.append((fi, f[j], t[j]-ti))
            anchors.append(ti)
    if not vectors:
        return empty
    return Landmarks(np.asarray(vectors, np.float32)/SCALE, np.asarray(anchors, np.int32))
