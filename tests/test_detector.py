import tempfile
from pathlib import Path
import unittest
import numpy as np
from sklearn.metrics import balanced_accuracy_score

from llm_text_forensics.demo_data import build_synthetic_corpus
from llm_text_forensics.detector import StylometricClassifier


class TestDetector(unittest.TestCase):
    def test_fit_predict_explain_and_roundtrip(self):
        texts, bin_y, _, groups = build_synthetic_corpus()
        # Hold out last 4 topics (16 rows)
        split = len(texts) - 16
        clf = StylometricClassifier(use_prompt_centering=True).fit(
            texts[:split], bin_y[:split], groups=groups[:split]
        )
        preds = clf.predict(texts[split:], groups=groups[split:])
        probs = clf.predict_proba(texts[split:], groups=groups[split:])
        self.assertEqual(len(preds), 16)
        self.assertTrue(np.allclose(probs.sum(axis=1), 1.0))
        self.assertGreaterEqual(balanced_accuracy_score(bin_y[split:], preds), 0.9)

        exp = clf.explain(texts[split + 1], top_k=5)
        self.assertIn(exp["predicted_label"], ("ai", "human"))
        self.assertEqual(len(exp["top_stylometric_drivers"]), 5)

        with tempfile.TemporaryDirectory() as tmpd:
            mpath = Path(tmpd) / "model.joblib"
            clf.save(mpath)
            loaded = StylometricClassifier.load(mpath)
            self.assertTrue(np.allclose(loaded.predict_proba(texts[split:]), clf.predict_proba(texts[split:])))


if __name__ == "__main__":
    unittest.main()
