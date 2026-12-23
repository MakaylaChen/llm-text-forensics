# llm-text-forensics

[English README](README.md)

**纯 CPU 运行的 AI 生成文本指纹分析、AI/人类文本检测与同题多模型归因工具包。**

本项目提取了 **101 维无长度偏置的文风、句法与排版指纹特征**（结合字符 `(2-5)` 与词级 `(1-2)` TF-IDF），用于识别 **AI 生成文本 vs 人类文本** 以及区分 **不同大模型家族的写作风格**，无需 GPU、不依赖外部大模型权重，并支持单篇特征贡献度可解释输出。

## 核心能力

1. **零训练指纹即时检测（`llm-forensics inspect`）**：即时分析任意文本的长破折号排版（空格 ` — ` vs 紧凑 `—`）、弯直引号/撇号、否定缩写、名词化密度、`not ... but` 转折句式、三段式排比与句子长度节奏。
2. **多视角分类器（`StylometricClassifier`）**：融合标准化文风特征 + 字符 n-gram + 词级 n-gram，同时支持 **AI vs 人类二分类** 与 **多模型作者归因**，并提供 `explain(text)` 输出最关键的判别特征。
3. **经验贝叶斯同题中心化（`empirical_bayes_center`）**：当多篇文本回答同一题目或主题时，通过经验贝叶斯收缩均值扣除题目背景干扰，突出真实写作风格差异。
4. **软单射因子图联合校正（`PromptGroupFactorGraph`）**：先通过独立 TF-IDF 余弦图核验同题组，再结合 `TypographyGuard` 排版硬约束联合消解同题模型重复碰撞。

## 快速开始

```bash
pip install -e .

# 1. 零训练即时文本指纹分析
llm-forensics inspect "Emerging quietly from modern engineering, this system operates not merely as software, but as a durable foundation — balancing speed, clarity, and precision."

# 2. 运行内置合成基准演示（不含任何外部或比赛私有数据）
llm-forensics demo

# 3. 使用自己的 CSV 训练与预测
llm-forensics train --input train.csv --text-col text --label-col label --out model.joblib
llm-forensics predict --model model.joblib --input test.csv --out preds.csv
```

## 许可证

基于 [Apache License 2.0](LICENSE) 开源。
