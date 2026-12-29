"""Unit tests for the contest scorer and the silence baseline."""
import csv
import os
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
STARTER = os.path.join(ROOT, "starter")
if STARTER not in sys.path:
    sys.path.insert(0, STARTER)

from score import TIMEOUT_S, evaluate, score  # noqa: E402


def _write_csv(path, fieldnames, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


class EvaluatePolicyTest(unittest.TestCase):
    def test_hold_cutoff_requires_delay_shorter_than_pause(self):
        pauses = [
            {"turn_id": "t0", "dur": 0.40, "label": "hold", "p": 0.9},
            {"turn_id": "t0", "dur": 0.80, "label": "eot", "p": 0.9},
        ]
        cut_early, lat_early = evaluate(pauses, threshold=0.5, delay=0.20)
        cut_late, lat_late = evaluate(pauses, threshold=0.5, delay=0.50)
        self.assertEqual(cut_early, 1.0)
        self.assertEqual(lat_early, 0.20)
        self.assertEqual(cut_late, 0.0)
        self.assertEqual(lat_late, 0.50)

    def test_low_eot_score_uses_timeout(self):
        pauses = [
            {"turn_id": "t0", "dur": 1.20, "label": "eot", "p": 0.1},
        ]
        cut, lat = evaluate(pauses, threshold=0.5, delay=0.20)
        self.assertEqual(cut, 0.0)
        self.assertEqual(lat, TIMEOUT_S)


class SilenceBaselineScoreTest(unittest.TestCase):
    def test_english_silence_is_timeout(self):
        result = self._score_silence("english")
        self.assertEqual(result["n_turns"], 100)
        self.assertEqual(result["n_pauses"], 248)
        self.assertAlmostEqual(result["latency"] * 1000, 1600, places=0)
        self.assertEqual(result["cutoff"], 0.0)

    def test_hindi_silence_is_850ms(self):
        result = self._score_silence("hindi")
        self.assertEqual(result["n_turns"], 100)
        self.assertEqual(result["n_pauses"], 248)
        self.assertAlmostEqual(result["latency"] * 1000, 850, places=0)
        self.assertLessEqual(result["cutoff"], 0.05)

    def _score_silence(self, lang):
        labels = os.path.join(ROOT, "eot_data", lang, "labels.csv")
        with tempfile.TemporaryDirectory() as tmp:
            pred = os.path.join(tmp, "pred.csv")
            rows = []
            with open(labels) as f:
                for r in csv.DictReader(f):
                    rows.append({
                        "turn_id": r["turn_id"],
                        "pause_index": r["pause_index"],
                        "p_eot": "1.0",
                    })
            _write_csv(pred, ["turn_id", "pause_index", "p_eot"], rows)
            return score(labels, pred, budget=0.05)


if __name__ == "__main__":
    unittest.main()
