# llm-text-forensics

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)

[中文说明 (README_zh.md)](README_zh.md)

**CPU-only stylometric forensics, AI-generated text detection, and prompt-group authorship attribution.**

`llm-text-forensics` extracts **101 length-invariant linguistic, morphological, and typographic fingerprints** (plus character & word n-grams) to distinguish **AI-written vs. human-written text** and attribute passages across **multiple LLM families**—with zero GPU requirements, zero external model weights, and human-readable explanations.

---

## Why Stylometric Forensics?

Many AI text detectors rely on heavy neural perplexity models or overfit raw passage length and topic words. `llm-text-forensics` takes a lightweight, interpretable approach:

1. **Length-Invariant Stylometry (101 features by default)** — Focuses on sentence-length ratios, clause rhythm, length-stabilized lexical richness (Herdan's *C*, Guiraud's *R*, hapax ratio), corpus IDF surprisal proxies, morphological suffix profiles, typographic signatures (spaced vs. tight em-dashes, curly vs. straight quotes/apostrophes), rhetorical templates (`not ... but`, triadic lists, participial openers), and standard function-word frequencies.
2. **Empirical Bayes Prompt Centering** — When multiple texts answer the same prompt or topic, subtracting an Empirical Bayes shrunk group mean ($\hat{\mu}_G = \frac{m}{m + \kappa}\bar{x}_G + \frac{\kappa}{m + \kappa}\bar{x}_{\text{global}}$) strips topic confounds while staying safe on small or partial groups.
3. **Multi-View Classifier + Feature Explanations** — Blends standardized stylometry with character `(2–5)` and word `(1–2)` TF-IDF logistic regression, and provides `explain(text)` to surface the top stylometric drivers behind every prediction.
4. **Prompt-Group Soft-Injective Factor Graph** — For multi-model attribution on shared prompts, confirms putative groups with an independent TF-IDF cosine graph, enforces configurable `TypographyGuard` invariants, and jointly resolves duplicate-author collisions without assuming every class appears in every group.

---

## Architecture

```mermaid
flowchart LR
    T["Input Text(s)"] --> F["StylometricFeatureExtractor (101 features)"]
    T --> CW["Char (2-5) & Word (1-2) TF-IDF"]
    F --> EB["Empirical Bayes Prompt Centering (optional)"]
    EB --> S["Stylometric Classifier + explain()"]
    CW --> B["Calibrated Log-Prob Blend"]
    S --> B
    B --> FG["PromptGroupFactorGraph + TypographyGuard (optional)"]
    FG --> OUT["Predictions & Forensic Report"]
```

---

## Installation

```bash
git clone https://github.com/MakaylaChen/llm-text-forensics.git
cd llm-text-forensics
pip install -e .
```

Dependencies: `numpy`, `scipy`, `scikit-learn`, `joblib` (CPU-only, installs in seconds).

---

## Quickstart

### 1. Zero-Training Forensic Inspection (CLI)

Analyze the writing style, typography, and rhetorical markers of any text immediately without training a model:

```bash
llm-forensics inspect "Emerging quietly from modern engineering, this system operates not merely as software, but as a durable foundation — balancing speed, clarity, and precision."
```

Example output:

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

### 2. Python API: Train, Predict, and Explain (`AI` vs. `Human` or Multi-LLM)

```python
from llm_text_forensics import StylometricClassifier, inspect_text

texts = [
    "It's messy in practice, isn't it? Half the time we just patched the config and hoped.",
    "Operating not merely as a patch, this pipeline establishes resilience, clarity, and precision — unifying every stage.",
    # ... more labeled passages
]
labels = ["human", "ai"]

clf = StylometricClassifier(include_length=False, use_prompt_centering=False)
clf.fit(texts, labels)

preds = clf.predict(texts)
explanation = clf.explain(texts[1], top_k=5)
print(explanation["predicted_label"], explanation["probabilities"])
print(explanation["top_stylometric_drivers"])
```

### 3. CLI: Train & Predict on Your Own CSV

```bash
# Train on any CSV with text and label columns (optional --group-col for prompt/topic)
llm-forensics train --input train.csv --text-col text --label-col label --group-col prompt_id --out model.joblib

# Predict on new passages
llm-forensics predict --model model.joblib --input test.csv --text-col text --group-col prompt_id --out predictions.csv

# Run the built-in self-contained synthetic benchmark demo
llm-forensics demo
```

### 4. Prompt-Group Joint Refinement (Factor Graph)

```python
import numpy as np
from llm_text_forensics import PromptGroupFactorGraph, TypographyGuard, TypographyRule

guard = TypographyGuard([
    TypographyRule(marker=" — ", allowed_labels={"llm-alpha"}),
    TypographyRule(marker="’", forbidden_labels={"llm-alpha", "llm-gamma"}),
])
fg = PromptGroupFactorGraph(beta_dup=1.2, guard=guard)
refined_indices, report = fg.refine(texts, class_names, prompt_groups, log_probs)
```

---

## Feature Taxonomy (`101` Length-Invariant Features)

| Block | Count | Signals Captured |
|---|---:|---|
| **Structural & Clause Rhythm** | 5 | Sentence-start/end/max length ratios, punctuation-split clause length mean & std |
| **Lexical Richness & Surprisal** | 17 | Herdan's *C*, Guiraud's *R*, TTR, hapax ratio, corpus IDF quantiles, rare-word rates, syllable complexity, character entropy |
| **Morphological Profile** | 8 | `-ing`, `-ed`, `-ly`, nominalizations (`-tion/-ment/-ness/-ity`), adjective suffixes (`-ous/-ive/-ful`), word-length buckets |
| **Typography & Punctuation** | 22 | Commas, semicolons, colons, spaced vs. tight em-dashes, en-dashes, curly vs. straight apostrophes & quotes, parentheses, italics, uppercase ratio |
| **Syntactic & Rhetorical Templates** | 6 | Participial/prepositional/determiner sentence openers, `not ... but` contrasts, negative contractions, triadic `, ..., and` lists |
| **Function Words** | 43 | Normalized frequencies across 43 high-signal English function words |

*(Pass `include_length=True` to `StylometricFeatureExtractor` / `StylometricClassifier` to append 5 raw length features for a 106-feature representation.)*

---

## Running Tests & Examples

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python examples/quickstart_ai_vs_human.py
PYTHONPATH=src python examples/quickstart_llm_attribution.py
```

---

## License

Licensed under the [Apache License 2.0](LICENSE).
