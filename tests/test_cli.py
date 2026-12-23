import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scipy.io.wavfile import write
from benchmarks.run import synth
from spectral_match.fingerprint import RATE

@unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg not installed")
class CLITest(unittest.TestCase):
    def test_wav_index_and_identify(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            track = synth(7, seconds=7)
            write(p/"reference.wav", RATE, track)
            write(p/"query.wav", RATE, track[2*RATE:5*RATE])
            base = [sys.executable, "-m", "spectral_match.cli", "--db", str(p/"db")]
            subprocess.run(base+["index", str(p/"reference.wav")], check=True, capture_output=True)
            response = subprocess.run(base+["identify", str(p/"query.wav")], check=True, capture_output=True, text=True)
            result = json.loads(response.stdout)
            self.assertEqual(result["title"], "reference")
            self.assertLess(abs(result["offset_seconds"]-2), 0.1)
