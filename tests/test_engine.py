"""Integration and unit tests."""
import unittest
import numpy as np
from spectral_match.fingerprint import RATE, fingerprint
from benchmarks.run import suite

class EngineTest(unittest.TestCase):
    def test_recognition(self):
        result=suite()
        pitch = result["cases"]["pitch_shift_0.4pct"]
        exact = result["exact_cases"]["pitch_shift_0.4pct"]
        self.assertIsNotNone(pitch)
        self.assertGreater(pitch["votes"], exact["votes"] if exact else 0)
        for name,val in result["cases"].items():
            if name in ("unknown","silence"):
                self.assertIsNone(val,name)
            else:
                self.assertIsNotNone(val,name)
                self.assertEqual(val["title"],"track-2",name)
                self.assertLess(abs(val["offset_seconds"]-4),0.10,name)
    def test_silence(self):
        self.assertEqual(len(fingerprint(np.zeros(RATE)).frames),0)

if __name__=="__main__":
    unittest.main()
