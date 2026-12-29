"""Causality checks: features may use audio only up to pause_start."""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
STARTER = os.path.join(ROOT, "starter")
if STARTER not in sys.path:
    sys.path.insert(0, STARTER)

from features import FEATURE_NAMES, N_FEATURES, extract_features, load_wav  # noqa: E402


class FeatureLayoutTest(unittest.TestCase):
    def test_feature_count_matches_names(self):
        self.assertEqual(N_FEATURES, 42)
        self.assertEqual(len(FEATURE_NAMES), N_FEATURES)
        self.assertNotIn("pause_end", FEATURE_NAMES)
        self.assertNotIn("pause_duration", FEATURE_NAMES)


class CausalPrefixTest(unittest.TestCase):
    def test_audio_after_pause_start_does_not_change_features(self):
        wav = os.path.join(ROOT, "eot_data", "english", "audio", "en__000.wav")
        x, sr = load_wav(wav)
        pause_start = 6.3
        feat, rise, fall = extract_features(x, sr, pause_start, 0)

        mutated = x.copy()
        cut = int(pause_start * sr)
        rng = np.random.default_rng(0)
        mutated[cut:] = rng.normal(0.0, 0.5, size=len(mutated) - cut).astype(np.float32)
        feat2, rise2, fall2 = extract_features(mutated, sr, pause_start, 0)

        np.testing.assert_array_equal(feat, feat2)
        self.assertEqual(rise, rise2)
        self.assertEqual(fall, fall2)

    def test_audio_before_pause_start_does_change_features(self):
        wav = os.path.join(ROOT, "eot_data", "english", "audio", "en__000.wav")
        x, sr = load_wav(wav)
        pause_start = 6.3
        feat, _, _ = extract_features(x, sr, pause_start, 0)

        muted = x.copy()
        cut = int(pause_start * sr)
        muted[:cut] = 0.0
        feat_muted, _, _ = extract_features(muted, sr, pause_start, 0)
        self.assertGreater(float(np.max(np.abs(feat - feat_muted))), 1.0)


if __name__ == "__main__":
    unittest.main()
