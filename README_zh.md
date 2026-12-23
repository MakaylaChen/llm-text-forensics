# llm-text-forensics

[English Detailed README](README.md)

**一个我从文本归因实践中抽离整理的纯 CPU AI 文本检测、写作指纹分析与同题多模型归因工具包。**

---

## 我为什么做这个项目

在做「AI 文本识别」和「大模型作者归因」实验的过程中，我发现常规分类器很容易踩中两个坑：

1. **长度与主题泄漏**：普通文本分类器很容易死记硬背文章字数或题目专有名词，一旦换了生成长度限制或遇到全新主题，效果就会明显回落。
2. **单篇孤立预测的盲区**：当多篇回答对应同一个题目或主题时，逐篇独立打分忽略了同题横向对比，很容易在相似模型上发生重复标签碰撞。

为了不依赖重型 GPU 大模型推理、又能保持可解释性，我把这套纯 CPU 特征工程与后处理引擎抽离整理成了独立的 Python 包 **`llm-text-forensics`**。无论是**判断一篇文章是 AI 还是人类写的**，还是**在多个 LLM 之间做作者归因**，都可以直接拿来用，并且能看清具体是哪些语言习惯触发了判断。

---

## 核心功能与我的设计思路

1. **101 维无长度偏置文风特征（`StylometricFeatureExtractor`）**
   - 默认 `include_length=False`，刻意剔除原始总字数/总字符数，转而刻画句长比值、标点分句节奏、去长度偏置词汇丰富度（Herdan's *C*、Guiraud's *R*、hapax 比例）、语料 IDF 罕见词分位、词缀形态（`-ing/-ed/-ly`、名词化、形容词后缀）、排版习惯（带空格长破折号 ` — ` vs 紧凑破折号 `—`、弯直引号/撇号）、修辞句式（`not ... but` 转折、`, ..., and` 三段式排比、分词开头）以及 43 个英文虚词频率。
2. **经验贝叶斯同题中心化（`empirical_bayes_center`）**
   - 当输入包含多篇同题/同主题回答时，用经验贝叶斯收缩均值 $\hat{\mu}_G = \frac{m}{m + \kappa}\bar{x}_G + \frac{\kappa}{m + \kappa}\bar{x}_{\text{global}}$（默认 $\kappa=3.0$，孤立样本不做偏移）扣除题目背景，把模型自身的文风差异凸显得更干净。
3. **三视角融合分类器与单篇解释（`StylometricClassifier`）**
   - 在对数概率空间融合标准化文风特征（`0.50`）、字符 `2–5` n-gram TF-IDF（`0.30`）与词级 `1–2` n-gram TF-IDF（`0.20`），提供 `explain(text, top_k=8)` 输出推动判断的最关键特征方向，并支持 `joblib` 持久化保存与加载。
4. **零训练即时文本指纹体检（`inspect_text`）**
   - 不需要训练模型，直接输入一段文本即可输出句长节奏、词汇复杂度、排版符号统计与人类可读的 AI/人类文风信号。
5. **同题软单射因子图与排版约束（`PromptGroupFactorGraph` + `TypographyGuard`）**
   - 先用独立的 TF-IDF 余弦相似度图（`verify_lexical_groups`）二次核验同题组连通性，再结合可自定义的排版硬约束（`TypographyRule`）与软重复惩罚（`beta_dup`）对题组做联合求解，支持锁定行保护（`locked`）、子集限定（`target_subset`）及按收益排序的修改比例上限（`max_edit_frac`）。

---

## 系统架构

```mermaid
flowchart LR
    T["输入文本"] --> F["StylometricFeatureExtractor (101 维特征)"]
    T --> CW["Char (2-5) & Word (1-2) TF-IDF"]
    F --> EB["经验贝叶斯同题中心化 (可选)"]
    EB --> S["文风逻辑回归 + explain()"]
    CW --> B["校准对数概率融合"]
    S --> B
    B --> FG["PromptGroupFactorGraph + TypographyGuard (可选)"]
    FG --> OUT["预测类别、概率分布与取证报告"]
```

---

## 安装与快速上手

纯 CPU 环境即可安装运行（仅依赖 `numpy`、`scipy`、`scikit-learn`、`joblib`）：

```bash
git clone https://github.com/MakaylaChen/llm-text-forensics.git
cd llm-text-forensics
pip install -e .
```

### 1. 零训练即时检测一段话

```bash
llm-forensics inspect "Emerging quietly from modern engineering, this system operates not merely as software, but as a durable foundation — balancing speed, clarity, and precision."
```

实际输出：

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

也支持从文件读取或输出 JSON：`llm-forensics inspect --file sample.txt --json`。

### 2. 运行内置合成基准演示

仓库内置了一套 16 个主题 × 4 种文风的完全自包含合成语料（`build_synthetic_corpus`，不含任何外部或私有比赛数据），可直接跑通端到端评估与解释：

```bash
llm-forensics demo
```

### 3. Python API 与自有 CSV 训练预测

```python
from llm_text_forensics import StylometricClassifier

clf = StylometricClassifier(include_length=False, use_prompt_centering=True)
clf.fit(train_texts, train_labels, groups=train_groups)

preds = clf.predict(test_texts, groups=test_groups)
explanation = clf.explain(test_texts[0], top_k=5)
clf.save("model.joblib")
```

命令行 CSV 全流程：

```bash
llm-forensics train --input train.csv --text-col text --label-col label --group-col prompt_id --out model.joblib
llm-forensics predict --model model.joblib --input test.csv --text-col text --group-col prompt_id --out predictions.csv
```

---

## 测试与示例

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python examples/quickstart_ai_vs_human.py
PYTHONPATH=src python examples/quickstart_llm_attribution.py
```

8 项单元测试覆盖特征维度与无长度偏置检查、经验贝叶斯收缩、分类器训练/预测/解释/序列化、因子图去重与排版锁定保护，以及全套 CLI 命令。

---

## 说明与限制

- **适用语言**：词缀、停用词 IDF 与 43 个虚词表主要针对英文散文/论述文本设计。
- **合成基准定位**：内置的 64 条合成示例仅用于开箱演示与测试，不涉及或分发任何外部私有数据；用于实际业务检测时，请用目标领域语料训练 `StylometricClassifier`。

---

## 开源协议

基于 [Apache License 2.0](LICENSE) 开源 —— Copyright 2026 Makayla Chen.
