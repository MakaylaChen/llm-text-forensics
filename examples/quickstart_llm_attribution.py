"""Quickstart: Multi-model attribution with Empirical Bayes centering and Factor Graph refinement."""

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold

from llm_text_forensics import PromptGroupFactorGraph, StylometricClassifier, TypographyGuard, TypographyRule
from llm_text_forensics.demo_data import build_synthetic_corpus


def main() -> None:
    texts, _, model_labels, groups = build_synthetic_corpus()
    grp = np.asarray(groups)
    labels = sorted(set(model_labels))

    oof_lp = np.zeros((len(texts), len(labels)))
    for tr_ix, va_ix in GroupKFold(4).split(texts, model_labels, grp):
        clf = StylometricClassifier(use_prompt_centering=True).fit(
            [texts[i] for i in tr_ix],
            [model_labels[i] for i in tr_ix],
            groups=grp[tr_ix],
        )
        oof_lp[va_ix] = clf.predict_log_proba([texts[i] for i in va_ix], groups=grp[va_ix])

    raw_preds = [labels[int(i)] for i in oof_lp.argmax(axis=1)]
    print(f"Raw per-passage Balanced Accuracy : {balanced_accuracy_score(model_labels, raw_preds):.4f}")

    guard = TypographyGuard([
        TypographyRule(marker=" — ", allowed_labels={"llm-alpha"}),
        TypographyRule(marker="’", forbidden_labels={"llm-alpha", "llm-gamma"}),
    ])
    fg = PromptGroupFactorGraph(beta_dup=1.5, guard=guard, max_edit_frac=0.5)
    refined_ix, info = fg.refine(texts, labels, grp, oof_lp)
    fg_preds = [labels[int(i)] for i in refined_ix]
    print(f"+ Factor Graph Balanced Accuracy  : {balanced_accuracy_score(model_labels, fg_preds):.4f} ({info})")


if __name__ == "__main__":
    main()
