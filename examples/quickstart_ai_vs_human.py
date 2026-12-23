"""Quickstart: Binary AI vs. Human text detection with feature explanations."""

from sklearn.metrics import classification_report
from sklearn.model_selection import GroupShuffleSplit

from llm_text_forensics import StylometricClassifier, inspect_text
from llm_text_forensics.demo_data import build_synthetic_corpus


def main() -> None:
    texts, binary_labels, _, groups = build_synthetic_corpus()

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(splitter.split(texts, binary_labels, groups))

    clf = StylometricClassifier(use_prompt_centering=False)
    clf.fit([texts[i] for i in train_idx], [binary_labels[i] for i in train_idx])

    preds = clf.predict([texts[i] for i in test_idx])
    print(classification_report([binary_labels[i] for i in test_idx], preds, digits=3))

    sample = texts[test_idx[1]]
    print("Zero-training forensic profile:", inspect_text(sample)["forensic_signals"])
    print("Classifier explanation:", clf.explain(sample, top_k=5))


if __name__ == "__main__":
    main()
