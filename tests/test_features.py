import unittest
import numpy as np

from llm_text_forensics.features import StylometricFeatureExtractor, empirical_bayes_center, inspect_text


class TestFeatures(unittest.TestCase):
    def test_extractor_shape_and_length_invariance(self):
        texts = [
            "Short casual note. It's fine, isn't it?",
            "Emerging quietly across complex horizons, this intricate system’s resilience deepens; "
            "moreover, it operates not merely as a tool, but as a luminous framework.",
        ]
        ext = StylometricFeatureExtractor(include_length=False).fit(texts)
        X = ext.transform(texts)
        self.assertEqual(X.shape, (2, len(ext.feature_names_)))
        self.assertTrue(np.isfinite(X).all())
        self.assertNotIn("log_words", ext.feature_names_)

        ext_len = StylometricFeatureExtractor(include_length=True).fit(texts)
        X_len = ext_len.transform(texts)
        self.assertEqual(X_len.shape[1], X.shape[1] + 5)

    def test_empirical_bayes_centering_singletons_and_groups(self):
        X = np.array([[10.0, 2.0], [12.0, 4.0], [14.0, 6.0], [100.0, 100.0]])
        groups = np.array([0, 0, 0, 1])
        Xc = empirical_bayes_center(X, groups, kappa=3.0)
        # Singleton group 1 receives zero adjustment
        self.assertTrue(np.allclose(Xc[3], [0.0, 0.0]))
        # Group 0 shrinks toward global mean
        self.assertFalse(np.allclose(Xc[:3], 0.0))

    def test_inspect_text_signals(self):
        ai_text = (
            "Emerging quietly from modern engineering, this system operates not merely as software, "
            "but as a durable foundation — balancing speed, clarity, and precision."
        )
        rep = inspect_text(ai_text)
        self.assertGreaterEqual(rep["typography"]["em_dash"], 1)
        self.assertEqual(rep["rhetorical_markers"]["not_but_contrasts"], 1)
        self.assertEqual(rep["rhetorical_markers"]["triadic_lists"], 1)
        self.assertTrue(len(rep["forensic_signals"]) >= 3)


if __name__ == "__main__":
    unittest.main()
