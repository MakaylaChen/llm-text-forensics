import unittest
import numpy as np

from llm_text_forensics.factor_graph import PromptGroupFactorGraph, verify_lexical_groups
from llm_text_forensics.typography import TypographyGuard, TypographyRule


class TestFactorGraph(unittest.TestCase):
    def test_resolves_duplicate_with_typography_and_locks(self):
        texts = [
            "Solar eclipse physics corona magnetic loops — measured carefully.",
            "Solar eclipse physics corona magnetic loops observed with precision.",
            "Solar eclipse physics corona magnetic loops recorded across observatories.",
        ]
        labels = ["model-a", "model-b", "model-c"]
        groups = np.array([0, 0, 0])
        # All initially strongly predict model-a, with model-b runner-up on row 1
        lp = np.array([
            [3.0, 0.5, 0.0],
            [1.1, 1.0, 0.0],
            [2.5, 0.2, 1.0],
        ])
        valid, inv, _ = verify_lexical_groups(texts, groups, min_sim=0.08, min_neighbors=1, min_size=2)
        self.assertTrue(valid.all())

        guard = TypographyGuard([
            TypographyRule(marker=" — ", allowed_labels={"model-a"}),
        ])
        fg = PromptGroupFactorGraph(beta_dup=1.5, dup_thresh=0.1, guard=guard, max_edit_frac=1.0)
        locked = np.array([False, False, True])
        out, info = fg.refine(texts, labels, groups, lp, locked=locked)
        # Row 0 has " — " so must stay model-a; Row 2 is locked; Row 1 resolves duplicate to model-b!
        self.assertEqual(out[0], 0)
        self.assertEqual(out[1], 1)
        self.assertEqual(out[2], 0)
        self.assertEqual(info["changed"], 1)

    def test_target_subset_leaves_other_classes_untouched(self):
        texts = [
            "Quantum entanglement bell inequality photon spin experiment.",
            "Quantum entanglement bell inequality photon polarization test.",
        ]
        labels = ["fam1-a", "fam1-b", "fam2-x"]
        groups = np.array([0, 0])
        lp = np.array([
            [2.0, 1.8, -1.0],
            [1.5, 1.4, 3.0],
        ])
        fg = PromptGroupFactorGraph(beta_dup=1.5, min_neighbors=1, max_edit_frac=1.0)
        out, _ = fg.refine(texts, labels, groups, lp, target_subset=["fam1-a", "fam1-b"])
        self.assertEqual(out[1], 2)


if __name__ == "__main__":
    unittest.main()
