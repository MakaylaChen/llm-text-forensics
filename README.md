# llm-text-forensics

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)

[中文详细说明 (README_zh.md)](README_zh.md)

**A pure-CPU toolkit I built for AI-generated text detection, stylometric fingerprinting, and prompt-group authorship attribution.**

---

## Why I Built This

While working on AI text detection and multi-LLM authorship attribution, I kept running into two limitations in typical off-the-shelf classifiers:

1. **Length and topic leakage**: Standard text classifiers easily latch onto passage length or prompt-specific content words. As soon as generation budgets shift or unseen topics appear, accuracy drops sharply.
2. **Independent per-passage blindness**: When multiple passages respond to the same prompt or topic, scoring each passage in isolation throws away valuable within-prompt contrast and frequently produces duplicate-author collisions on closely matched candidates.

To address both problems without relying on heavy GPU language-model inference, I extracted and refactored the pure-CPU stylometric engine from my experiments into **`llm-text-forensics`**. My goal is a lightweight, transparent, and reproducible Python package that works both for **binary AI-vs-Human detection** and **fine-grained multi-LLM attribution**, while showing *why* a passage was flagged.

---

## Key Capabilities & Design Choices

- **101 Length-Invariant Stylometric Fingerprints (`StylometricFeatureExtractor`)**
  By default (`include_length=False`), I intentionally exclude raw word/character counts and instead measure structural ratios, clause rhythm, length-stabilized lexical richness (Herdan's *C*, Guiraud's *R*, hapax legomena ratio), corpus IDF surprisal quantiles, morphological suffix density, punctuation/typography markers (spaced vs. tight em-dashes, curly vs. straight quotes/apostrophes), rhetorical templates (`not ... but` contrasts, triadic `, ..., and` cadence, participial openers), and 43 English function-word rates.
- **Empirical Bayes Prompt Centering (`empirical_bayes_center`)**
  When texts are grouped by prompt or topic, I subtract an Empirical Bayes shrunk group mean:

  $$\hat{\mu}_G = \frac{m}{m + \kappa}\,\bar{x}_G + \frac{\kappa}{m + \kappa}\,\bar{x}_{\text{global}}$$

  with shrinkage strength $\kappa = 3.0$ (leaving singletons unadjusted). This strips topic bias cleanly without destabilizing small or partially observed groups.
- **Multi-View Blend + Feature Explanations (`StylometricClassifier`)**
  Blends standardized stylometric features (`0.50`) with character `2–5` TF-IDF (`0.30`) and word `1–2` TF-IDF (`0.20`) in log-probability space, and exposes `explain(text, top_k=8)` so I can inspect the exact stylometric drivers pushing a decision toward one label over the runner-up.
- **Zero-Training Forensic Inspector (`inspect_text`)**
  Even without fitting a classifier, `inspect_text(text)` extracts sentence rhythm, lexical richness, typography counts, rhetorical markers, and human-readable forensic signals for any passage.
- **Prompt-Group Soft-Injective Factor Graph (`PromptGroupFactorGraph`)**
  For multi-author attribution on shared prompts, I first verify putative clusters using an independent TF-IDF cosine graph (`verify_lexical_groups`), enforce configurable `TypographyGuard` rules, and run exact enumeration over top-$k$ candidates per row with a soft duplicate penalty (`beta_dup`), optional pairwise contrasts (`pairwise_fn`), and rank-and-cap edit budgeting (`max_edit_frac`).

---

## Architecture

```mermaid
flowchart LR
    T["Input Passage(s)"] --> F["StylometricFeatureExtractor (101 features)"]
    T --> CW["Char (2-5) & Word (1-2) TF-IDF"]
    F --> EB["Empirical Bayes Prompt Centering (optional)"]
    EB --> S["Stylometric Logistic Regression + explain()"]
    CW --> B["Calibrated Log-Prob Blend"]
    S --> B
    B --> FG["PromptGroupFactorGraph + TypographyGuard (optional)"]
    FG --> OUT["Predictions, Probabilities & Forensic Report"]
```

---

## Installation

`llm-text-forensics` runs entirely on CPU with minimal dependencies (`numpy`, `scipy`, `scikit-learn`, `joblib`):

```bash
git clone https://github.com/MakaylaChen/llm-text-forensics.git
cd llm-text-forensics
pip install -e .
```

After installation, the `llm-forensics` CLI command is available in your environment (or you can invoke `python -m llm_text_forensics.cli`).

---

## Quickstart

### 1. Zero-Training Forensic Inspection (CLI)

To inspect the writing fingerprints of a passage right away—no training data needed:

```bash
llm-forensics inspect "Emerging quietly from modern engineering, this system operates not merely as software, but as a durable foundation — balancing speed, clarity, and precision."
```

Observed output:

```text
=== Stylometric Forensic Profile ===
Length     : 22 words, 1 sentences, 21 unique words
Rhythm     : mean=22.0 w/sent (std=0.0), Herdan's C=0.985, nominalization=13.6%
Typography : em-dash=1 (spaced=1, tight=0), apos(’/' )=0/0, quotes(“”/")=0/0, ;=0, :=0
Rhetoric   : not..but=1, triads=1, participle-open=1, neg-contractions=0
Signals    :
  - Uses em-dashes (1x, spaced (` — `))
  - Contains 'not/never ... but' rhetorical contrast (1x)
  - Contains triadic ', ..., and' cadence (1x)
  - Uses participial sentence openers (1/1 sentences)
  - Elevated nominalization density (13.6%)
```

You can also pass a file or request structured JSON:

```bash
llm-forensics inspect --file sample.txt --json
```

### 2. Built-in Synthetic Benchmark Demo

I included a 100% self-contained synthetic benchmark corpus (`build_synthetic_corpus`, 64 passages across 16 topics and 4 distinct styles—zero external or private competition data) so anyone can verify the end-to-end pipeline immediately:

```bash
llm-forensics demo
```

Observed output:

```text
=== llm-text-forensics Synthetic Benchmark Demo (GroupKFold by Topic) ===
Dataset                   : 64 passages across 16 topics (zero external data)
Task 1 (AI vs Human)  BA  : 1.0000
Task 2 (4-Class Auth) BA  : 1.0000 -> +FactorGraph: 1.0000 (changed=0)
Sample Explanation        : pred=ai probs={'ai': 0.9373, 'human': 0.0627}
  content_idf_mean             -0.2108 -> human
  idf_mean                     -0.1968 -> human
  fw_it                        +0.0919 -> ai
  has_straight_apostrophe      -0.0894 -> human
  word_len_std                 +0.0837 -> ai
```

---

## Python API Guide

### Binary AI-vs-Human Detection + Explainability

```python
from llm_text_forensics import StylometricClassifier, inspect_text

texts = [
    "It's messy in practice, isn't it? Half the time we just patched the config and hoped.",
    "Operating not merely as a patch, this pipeline establishes resilience, clarity, and precision — unifying every stage.",
    # ... add your labeled training corpus
]
labels = ["human", "ai"]

clf = StylometricClassifier(
    include_length=False,
    use_prompt_centering=False,
    weights=(0.50, 0.30, 0.20),
)
clf.fit(texts, labels)

preds = clf.predict(texts)
probs = clf.predict_proba(texts)

# Inspect zero-training surface cues & model feature contributions
profile = inspect_text(texts[1])
explanation = clf.explain(texts[1], top_k=5)
print(explanation["predicted_label"], explanation["probabilities"])
print(explanation["top_stylometric_drivers"])

# Save and reload
clf.save("ai_detector.joblib")
loaded = StylometricClassifier.load("ai_detector.joblib")
```

### Multi-Model Attribution with Prompt Centering & Factor Graph

When evaluating multiple models answering shared prompts (`prompt_groups`), pass `groups` during training/inference and optionally refine joint assignments with `PromptGroupFactorGraph` and `TypographyGuard`:

```python
import numpy as np
from llm_text_forensics import (
    PromptGroupFactorGraph,
    StylometricClassifier,
    TypographyGuard,
    TypographyRule,
)

# 1. Fit & score with Empirical Bayes prompt centering
clf = StylometricClassifier(use_prompt_centering=True, eb_kappa=3.0)
clf.fit(train_texts, train_labels, groups=train_groups)
log_probs = clf.predict_log_proba(test_texts, groups=test_groups)

# 2. Configure optional typographic invariants
guard = TypographyGuard([
    TypographyRule(marker=" — ", allowed_labels={"llm-alpha"}),
    TypographyRule(marker="’", forbidden_labels={"llm-alpha", "llm-gamma"}),
])

# 3. Jointly refine predictions inside lexically verified prompt groups
fg = PromptGroupFactorGraph(
    beta_dup=1.2,
    dup_thresh=0.15,
    swap_thresh=0.70,
    topk=3,
    min_lex_sim=0.08,
    min_neighbors=1,
    max_edit_frac=0.25,
    guard=guard,
)
class_names = list(clf.classes_)
refined_indices, report = fg.refine(
    test_texts,
    class_names,
    test_groups,
    log_probs,
    locked=None,          # optional boolean mask of frozen rows
    target_subset=None,   # optional list of classes to scope refinement to
    pairwise_fn=None,     # optional (u, v, c1, c2) -> pairwise contrast score
)
refined_labels = [class_names[i] for i in refined_indices]
print(report)
```

---

## CLI Reference

| Command | Purpose | Key Options |
|---|---|---|
| `llm-forensics inspect [TEXT]` | Zero-training forensic profile of a single text | `--file`, `--json` |
| `llm-forensics demo` | Run built-in 16-topic synthetic AI/Human & multi-LLM demo | — |
| `llm-forensics train` | Fit `StylometricClassifier` on a UTF-8 CSV and save `.joblib` | `-i/--input`, `--text-col` (`text`), `--label-col` (`label`), `--group-col`, `--include-length`, `-o/--out` |
| `llm-forensics predict` | Run batch inference from CSV to CSV (`predicted_label` + `prob_*`) | `-m/--model`, `-i/--input`, `--text-col` (`text`), `--group-col`, `-o/--out` |

Example CSV training & prediction workflow:

```bash
llm-forensics train \
  --input train.csv \
  --text-col text \
  --label-col label \
  --group-col prompt_id \
  --out model.joblib

llm-forensics predict \
  --model model.joblib \
  --input test.csv \
  --text-col text \
  --group-col prompt_id \
  --out predictions.csv
```

---

## Feature Taxonomy (`101` Default Features)

| Feature Block | Count | What It Measures |
|---|---:|---|
| **Structural & Clause Rhythm** | 5 | First/last/max sentence length relative to passage mean; punctuation-delimited clause length mean & std |
| **Lexical Richness & Surprisal** | 17 | Word length mean/std, content-word length & ratio, TTR, Guiraud's *R*, Herdan's *C*, hapax ratio, corpus IDF mean/q75/q90, content IDF mean, rare-word rates (`>4.5`, `>5.5`), syllables/word, polysyllabic ratio, Shannon character entropy |
| **Morphological Profile** | 8 | `-ing`, `-ed`, `-ly`, nominalizations (`-tion/-sion/-ment/-ness/-ity/-ance/-ence`), adjective suffixes (`-ous/-ive/-ful/-less/-al/-ic/-able/-ible`), word-length buckets (`>=8`, `>=10`, `<=3`) |
| **Typography & Punctuation** | 22 | Comma per word/sentence, semicolons, colons, intra-word hyphens, em-dashes (total, per-sentence, spaced ` — `, tight `\w—\w`), en-dashes, curly vs. straight apostrophes & double quotes, parentheses, italics, uppercase ratio |
| **Syntactic & Rhetorical Templates** | 6 | Participial/prepositional/determiner sentence openers, `not/no/never ... but` contrasts, negative contractions (`n't`), triadic `, ..., and` lists |
| **Function Words** | 43 | Normalized frequencies across 43 standard English function words (`the`, `a`, `an`, `and`, `but`, `yet`, `however`-free core set, pronouns, auxiliaries) |

Setting `include_length=True` appends 5 raw length features (`log_words`, `log_chars`, `sentence_count`, `sentence_len_mean`, `sentence_len_std`) for a total of **106 features**.

---

## Project Structure

```text
llm-text-forensics/
├── LICENSE
├── README.md
├── README_zh.md
├── pyproject.toml
├── examples/
│   ├── quickstart_ai_vs_human.py
│   └── quickstart_llm_attribution.py
├── src/llm_text_forensics/
│   ├── __init__.py
│   ├── cli.py            # CLI entrypoint (`inspect`, `demo`, `train`, `predict`)
│   ├── demo_data.py      # Self-contained 16-topic synthetic corpus
│   ├── detector.py       # StylometricClassifier + explain() + joblib I/O
│   ├── factor_graph.py   # PromptGroupFactorGraph + verify_lexical_groups
│   ├── features.py       # 101-dim stylometry + Empirical Bayes centering + inspect_text
│   └── typography.py     # TypographyRule & TypographyGuard constraints
└── tests/
    ├── test_cli.py
    ├── test_detector.py
    ├── test_factor_graph.py
    └── test_features.py
```

---

## Running Tests & Examples

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python examples/quickstart_ai_vs_human.py
PYTHONPATH=src python examples/quickstart_llm_attribution.py
```

All 8 unit tests cover feature extraction, Empirical Bayes shrinkage on groups/singletons, classifier fit/predict/explain/serialization, factor-graph duplicate resolution with typography/locking constraints, and end-to-end CLI workflows.

---

## Limitations & Scope

- **Language focus**: The morphological suffixes, English stop-word IDF filter, and 43 function-word features are designed primarily for English prose.
- **Synthetic demo vs. real-world corpora**: The built-in 64-passage synthetic corpus exists solely to verify and demonstrate the pipeline without redistributing third-party or private benchmark data; for production detection, fit `StylometricClassifier` on a representative sample of your target domain.
- **No external telemetry or model downloads**: Everything executes locally on CPU.

---

## License

Licensed under the [Apache License 2.0](LICENSE) — Copyright 2026 Makayla Chen.
