"""Deterministic audio corpus and controlled comparison. Run from repository root."""
import argparse
import json
import platform
import tempfile
import time
from importlib.metadata import version
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
from spectral_match.fingerprint import RATE
from spectral_match.engine import Engine
from spectral_match.exact import ExactIndex

def synth(seed, seconds=15, pitch=1.0):
    rng = np.random.default_rng(seed)
    x = np.zeros(seconds*RATE, dtype=np.float32)
    # Distinct, deterministic sequences of randomized notes/chords.
    for start in np.arange(0, seconds-0.3, 0.21):
        dur = rng.uniform(.17,.46)
        t = np.arange(int(dur*RATE))/RATE
        env = np.minimum(t/.025,1)*np.exp(-t/(dur*.55))*np.minimum((dur-t)/.03,1)
        frequencies = rng.choice(np.arange(150, 2300, 17),size=3,replace=False)
        signal = sum(np.sin(2*np.pi*f*pitch*t+rng.uniform(0,6.28)) +
                     .35*np.sin(2*np.pi*f*pitch*2*t) for f in frequencies)
        i = int(start*RATE)
        n = min(len(t),len(x)-i)
        x[i:i+n] += (env*signal)[:n]
    return x/max(np.max(np.abs(x)),1e-8)

def suite():
    tracks = [synth(seed) for seed in range(4)]
    with tempfile.TemporaryDirectory() as db:
        e = Engine(db)
        try:
            exact_index = ExactIndex()
            counts = []
            for i, x in enumerate(tracks):
                tid, count = e.add(x, f"track-{i}")
                exact_index.add(x, f"track-{i}", tid)
                counts.append(count)
        finally:
            e.close()
        e = Engine(db) # Persistence check.
        try:
            rng = np.random.default_rng(99)
            clip = tracks[2][4*RATE+73:9*RATE+73].copy()
            noise = rng.normal(0,1,len(clip))
            noise *= np.sqrt(np.mean(clip**2)/np.mean(noise**2))/10**(8/20)
            shifted = synth(2,pitch=1.004)[4*RATE+73:9*RATE+73]
            tests = {
                "clean":clip,
                "gain_change":clip*.17,
                "white_noise_8dB":clip+noise,
                "pitch_shift_0.4pct":shifted,
                "slight_speed_change":resample_poly(clip, 1000,1003),
                "unknown":synth(34)[3*RATE:8*RATE],
                "silence":np.zeros(5*RATE),
            }
            results = {}
            exact_results = {}
            timings = {}
            for label, audio in tests.items():
                t0 = time.perf_counter()
                result = e.recognize(audio)
                fuzzy_ms = (time.perf_counter()-t0)*1000
                t0 = time.perf_counter()
                exact = exact_index.recognize(audio)
                exact_ms = (time.perf_counter()-t0)*1000
                results[label] = vars(result) if result else None
                exact_results[label] = vars(exact) if exact else None
                timings[label] = {"fuzzy_ms": round(fuzzy_ms, 2), "exact_ms": round(exact_ms, 2)}
            return {"indexed_landmarks": counts, "cases": results, "exact_cases": exact_results,
                    "timings": timings, "environment": {"python": platform.python_version(),
                    "numpy": np.__version__, "scipy": version("scipy"), "qdrant-client": version("qdrant-client")}}
        finally:
            e.close()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    output = json.dumps(suite(), indent=2)
    if args.out:
        args.out.write_text(output + "\n")
    print(output)

if __name__ == "__main__":
    main()
