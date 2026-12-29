"""Reproduce the shipped handout delay numbers with the frozen model."""
import csv
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
STARTER = os.path.join(ROOT, "starter")
if STARTER not in sys.path:
    sys.path.insert(0, STARTER)

from score import score  # noqa: E402


def _run_predict(data_dir, out_csv):
    subprocess.check_call(
        [
            sys.executable,
            os.path.join(STARTER, "predict.py"),
            "--data_dir",
            data_dir,
            "--out",
            out_csv,
        ],
        cwd=STARTER,
    )


class HandoutReproductionTest(unittest.TestCase):
    def test_english_and_hindi_handout_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            en_pred = os.path.join(tmp, "en.csv")
            hi_pred = os.path.join(tmp, "hi.csv")
            _run_predict(os.path.join(ROOT, "eot_data", "english"), en_pred)
            _run_predict(os.path.join(ROOT, "eot_data", "hindi"), hi_pred)

            with open(en_pred) as f:
                en_rows = list(csv.DictReader(f))
            with open(hi_pred) as f:
                hi_rows = list(csv.DictReader(f))
            self.assertEqual(list(en_rows[0].keys()), ["turn_id", "pause_index", "p_eot"])
            self.assertEqual(len(en_rows), 248)
            self.assertEqual(len(hi_rows), 248)

            en = score(
                os.path.join(ROOT, "eot_data", "english", "labels.csv"),
                en_pred,
            )
            hi = score(
                os.path.join(ROOT, "eot_data", "hindi", "labels.csv"),
                hi_pred,
            )
            self.assertAlmostEqual(en["latency"] * 1000, 1000, places=0)
            self.assertLessEqual(en["cutoff"], 0.05)
            self.assertAlmostEqual(en["auc"], 0.838, places=3)
            self.assertAlmostEqual(hi["latency"] * 1000, 781, places=0)
            self.assertLessEqual(hi["cutoff"], 0.05)
            self.assertAlmostEqual(hi["auc"], 0.857, places=3)


if __name__ == "__main__":
    unittest.main()
