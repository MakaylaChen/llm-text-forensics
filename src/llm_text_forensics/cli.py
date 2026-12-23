"""Command-line interface for llm-text-forensics."""

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import List, Optional, Sequence

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold

from .demo_data import build_synthetic_corpus
from .detector import StylometricClassifier
from .factor_graph import PromptGroupFactorGraph
from .features import inspect_text
from .typography import TypographyGuard, TypographyRule


def _cmd_inspect(args: argparse.Namespace) -> int:
    if args.file:
        text = Path(args.file).read_text(encoding="utf-8")
    elif args.text is not None:
        text = args.text
    else:
        text = sys.stdin.read()

    report = inspect_text(text)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    c = report["counts"]
    r = report["rhythm"]
    t = report["typography"]
    m = report["rhetorical_markers"]
    print(f"=== Stylometric Forensic Profile ===")
    print(f"Length     : {c['words']} words, {c['sentences']} sentences, {c['unique_words']} unique words")
    print(f"Rhythm     : mean={r['mean_sentence_words']} w/sent (std={r['std_sentence_words']}), "
          f"Herdan's C={r['herdan_c_lexical_richness']}, nominalization={r['nominalization_ratio']:.1%}")
    print(f"Typography : em-dash={t['em_dash']} (spaced={t['spaced_em_dash']}, tight={t['tight_em_dash']}), "
          f"apos(’/' )={t['curly_apostrophe']}/{t['straight_apostrophe']}, "
          f"quotes(“”/\")={t['curly_double_quotes']}/{t['straight_double_quotes']}, ;={t['semicolons']}, :={t['colons']}")
    print(f"Rhetoric   : not..but={m['not_but_contrasts']}, triads={m['triadic_lists']}, "
          f"participle-open={m['participial_openers']}, neg-contractions={m['negative_contractions']}")
    if report["forensic_signals"]:
        print("Signals    :")
        for sig in report["forensic_signals"]:
            print(f"  - {sig}")
    else:
        print("Signals    : (text too short or neutral)")
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    texts, bin_y, mod_y, groups = build_synthetic_corpus()
    grp_arr = np.asarray(groups)
    n_splits = 4

    # 1. GroupKFold AI vs Human detection
    oof_bin: List[str] = [""] * len(texts)
    for tr_ix, va_ix in GroupKFold(n_splits).split(texts, bin_y, grp_arr):
        clf = StylometricClassifier(use_prompt_centering=True).fit(
            [texts[i] for i in tr_ix],
            [bin_y[i] for i in tr_ix],
            groups=grp_arr[tr_ix],
        )
        preds = clf.predict([texts[i] for i in va_ix], groups=grp_arr[va_ix])
        for i, p in zip(va_ix, preds):
            oof_bin[i] = str(p)
    ba_bin = balanced_accuracy_score(bin_y, oof_bin)

    # 2. GroupKFold 4-class attribution + PromptGroupFactorGraph
    labels = sorted(set(mod_y))
    oof_lp = np.zeros((len(texts), len(labels)))
    for tr_ix, va_ix in GroupKFold(n_splits).split(texts, mod_y, grp_arr):
        clf = StylometricClassifier(use_prompt_centering=True).fit(
            [texts[i] for i in tr_ix],
            [mod_y[i] for i in tr_ix],
            groups=grp_arr[tr_ix],
        )
        oof_lp[va_ix] = clf.predict_log_proba([texts[i] for i in va_ix], groups=grp_arr[va_ix])

    raw_preds = [labels[int(i)] for i in oof_lp.argmax(axis=1)]
    ba_raw = balanced_accuracy_score(mod_y, raw_preds)

    guard = TypographyGuard([
        TypographyRule(marker=" — ", allowed_labels={"llm-alpha"}),
        TypographyRule(marker="’", forbidden_labels={"llm-alpha", "llm-gamma"}),
    ])
    fg = PromptGroupFactorGraph(beta_dup=1.5, guard=guard, max_edit_frac=0.5)
    refined_ix, fg_info = fg.refine(texts, labels, grp_arr, oof_lp)
    fg_preds = [labels[int(i)] for i in refined_ix]
    ba_fg = balanced_accuracy_score(mod_y, fg_preds)

    # Fit full model on all except last topic and explain a held-out AI passage
    full_clf = StylometricClassifier(use_prompt_centering=False).fit(texts[:-4], bin_y[:-4])
    exp = full_clf.explain(texts[-3], top_k=5)

    print("=== llm-text-forensics Synthetic Benchmark Demo (GroupKFold by Topic) ===")
    print(f"Dataset                   : {len(texts)} passages across {len(set(groups))} topics (zero external data)")
    print(f"Task 1 (AI vs Human)  BA  : {ba_bin:.4f}")
    print(f"Task 2 (4-Class Auth) BA  : {ba_raw:.4f} -> +FactorGraph: {ba_fg:.4f} (changed={fg_info['changed']})")
    print(f"Sample Explanation        : pred={exp['predicted_label']} probs={exp['probabilities']}")
    for drv in exp["top_stylometric_drivers"]:
        print(f"  {drv['feature']:28s} {drv['contribution']:+.4f} -> {drv['direction']}")
    return 0


def _read_csv_rows(path: Path, text_col: str, label_col: Optional[str], group_col: Optional[str]):
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
    texts = [r[text_col] for r in rows]
    labels = [r[label_col] for r in rows] if label_col else None
    groups = None
    if group_col:
        raw_g = [r[group_col] for r in rows]
        uniq = {g: i for i, g in enumerate(sorted(set(raw_g)))}
        groups = np.array([uniq[g] for g in raw_g], dtype=np.int64)
    return rows, texts, labels, groups


def _cmd_train(args: argparse.Namespace) -> int:
    _, texts, labels, groups = _read_csv_rows(Path(args.input), args.text_col, args.label_col, args.group_col)
    assert labels is not None
    clf = StylometricClassifier(
        include_length=args.include_length,
        use_prompt_centering=groups is not None,
    ).fit(texts, labels, groups=groups)
    clf.save(args.out)
    print(f"Trained StylometricClassifier on {len(texts)} rows ({len(clf.classes_)} classes) -> {args.out}")
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    clf = StylometricClassifier.load(args.model)
    rows, texts, _, groups = _read_csv_rows(Path(args.input), args.text_col, None, args.group_col)
    probs = clf.predict_proba(texts, groups=groups)
    preds = clf.classes_[probs.argmax(axis=1)]
    out_path = Path(args.out)
    fieldnames = list(rows[0].keys()) + ["predicted_label"] + [f"prob_{c}" for c in clf.classes_]
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r, pred, p_row in zip(rows, preds, probs):
            rec = dict(r)
            rec["predicted_label"] = str(pred)
            for c, pv in zip(clf.classes_, p_row):
                rec[f"prob_{c}"] = f"{float(pv):.6f}"
            writer.writerow(rec)
    print(f"Wrote {len(rows)} predictions to {out_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="llm-forensics",
        description="CPU-only AI text forensics, stylometric detection, and prompt-group attribution.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect stylometric & typographic fingerprints of a passage")
    p_ins.add_argument("text", nargs="?", default=None, help="Raw text to inspect (or use --file / stdin)")
    p_ins.add_argument("--file", "-f", help="Path to UTF-8 text file")
    p_ins.add_argument("--json", action="store_true", help="Output JSON")
    p_ins.set_defaults(func=_cmd_inspect)

    p_demo = sub.add_parser("demo", help="Run built-in AI-vs-Human and Multi-LLM Factor Graph demo")
    p_demo.set_defaults(func=_cmd_demo)

    p_tr = sub.add_parser("train", help="Train a StylometricClassifier from a CSV file")
    p_tr.add_argument("--input", "-i", required=True, help="Input CSV path")
    p_tr.add_argument("--text-col", default="text", help="Text column name")
    p_tr.add_argument("--label-col", default="label", help="Label column name")
    p_tr.add_argument("--group-col", default=None, help="Optional prompt/topic group column")
    p_tr.add_argument("--include-length", action="store_true", help="Include raw length features")
    p_tr.add_argument("--out", "-o", required=True, help="Output .joblib model path")
    p_tr.set_defaults(func=_cmd_train)

    p_pr = sub.add_parser("predict", help="Run inference with a trained StylometricClassifier CSV->CSV")
    p_pr.add_argument("--model", "-m", required=True, help="Trained .joblib model path")
    p_pr.add_argument("--input", "-i", required=True, help="Input CSV path")
    p_pr.add_argument("--text-col", default="text", help="Text column name")
    p_pr.add_argument("--group-col", default=None, help="Optional prompt/topic group column")
    p_pr.add_argument("--out", "-o", required=True, help="Output CSV path")
    p_pr.set_defaults(func=_cmd_predict)

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
