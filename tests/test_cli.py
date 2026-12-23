import csv
import io
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
import unittest

from llm_text_forensics.cli import main


class TestCLI(unittest.TestCase):
    def test_cli_inspect_and_demo(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["inspect", "--json", "When you look closely, it isn't simple—just messy notes."])
        self.assertEqual(rc, 0)
        self.assertIn('"em_dash": 1', buf.getvalue())

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc2 = main(["demo"])
        self.assertEqual(rc2, 0)
        self.assertIn("Task 1 (AI vs Human)", buf2.getvalue())

    def test_cli_train_and_predict_csv(self):
        from llm_text_forensics.demo_data import build_synthetic_corpus
        texts, bin_y, _, groups = build_synthetic_corpus()
        with tempfile.TemporaryDirectory() as tmpd:
            tmp = Path(tmpd)
            tr_csv = tmp / "train.csv"
            te_csv = tmp / "test.csv"
            mdl = tmp / "clf.joblib"
            out_csv = tmp / "preds.csv"
            with tr_csv.open("w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["text", "label", "prompt_id"])
                for t, y, g in zip(texts[:48], bin_y[:48], groups[:48]):
                    w.writerow([t, y, g])
            with te_csv.open("w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["text", "prompt_id"])
                for t, g in zip(texts[48:], groups[48:]):
                    w.writerow([t, g])
            self.assertEqual(main(["train", "-i", str(tr_csv), "--group-col", "prompt_id", "-o", str(mdl)]), 0)
            self.assertEqual(main(["predict", "-m", str(mdl), "-i", str(te_csv), "--group-col", "prompt_id", "-o", str(out_csv)]), 0)
            with out_csv.open(encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), len(texts) - 48)
            self.assertTrue(all(r["predicted_label"] in ("ai", "human") for r in rows))


if __name__ == "__main__":
    unittest.main()
