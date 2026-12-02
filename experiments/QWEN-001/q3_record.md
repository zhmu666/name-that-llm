# QWEN-001 / Q3 外部数据清洗与构建

2026-11-21。输入使用本地 Open Pool 主表、Benchmarks Proxy 和 Gemini 3.7 隔离表。隔离表只进入审计。官方数据用于核验标签和检查重合，固定验证组沿用 EXP-001 中保存的 30 个组。

## 复现

```powershell
.\.venv\Scripts\python.exe -B src/qwen/build_q3_data.py
```

清单记录输入及代码哈希、依赖版本、抽样参数、输出哈希和字段。每行有原始数据集、原文件、记录序号、原始 ID 或 CSV 行号、文本哈希和其他来源信息。此前 Q0 的同名[来源报告](q0_reports/source_distribution.csv)和[重合报告](q0_reports/overlap_report.csv)保留在 `q0_reports/`。

## 证据与口径

- **A 级**要求已记录的提供方核验和支持该标签的确切服务 ID，或限于提供方、文件和模型范围的明确上游版本核验。规则以本地 `source_protocol.csv` 为证据。已人工列出 `qwen3.8-max-0902` 等明确别名。类似的 prime 路由缺少等价证据，继续待确认。部分明确记录了核验的 Vertex、Anthropic 及 Gemini AI Studio 记录可在聚合表返回 ID 缺失时进入 A。Kaggle Proxy 的请求 slug 和缺少独立核验的中转来源保留在 B。
- **B 级**保留目标标签已知、实际服务版本尚待确认的记录，包括隔离的 Gemini 3.7。**C 级**包含确知的服务标签冲突、量化衍生版本或不合格记录。
- 许可单独判定。Open Pool 的行级许可须与本地 `sources.csv` 的上游声明一致。CC BY、CC BY-SA、CC0 按其公开声明用于本地候选池，保留署名来源。Proxy 的 `sy` bank 有 README 的上游许可声明，`pv` bank 的许可保持 unknown。许可状态基于本地声明，后续发布需保留对应署名及适用条款。
- 用 NFKC 和折叠空白后的文本哈希检查完全重复，与 Q0 的口径一致。官方答案近重复用 5 词 shingles，至少 8 个低频共享项，并须满足 Jaccard ≥ 0.35 或较短文本包含率 ≥ 0.50。该启发式用于发现复用片段，无法覆盖意译。
- 外部题干用 Open Pool 的 canonical prompt 表和 Proxy 的 request，移除可识别的固定篇幅指令后检查精确重合。近似题干用 3 词 shingles，至少 3 个低频共享项且 Jaccard ≥ 0.80。外部题干复用本身用于审计，同一题目的多个不同模型答案可共存。
- 官方 CSV 只含 `prompt_id`。无法对官方题干做逐题精确或近似比较。入选行均标记 `unverified_official_prompt_text_unavailable`。已检查上游泄漏标记及移除 ID，排除已知使用重构官方题目的高风险来源和文档中明确使用官方训练判别器作门禁的来源。Open Pool 聚合构建仍有官方数据影响，固定验证结果应结合这一限制解释。
- 重复文本若有标签冲突或命中泄漏证据，整组排除。其余优先保留 A、许可允许且带具体返回 ID 的记录，同等条件优先 Open Pool，再以来源和记录顺序确定。保留同文本的其他审计 ID。
- 用种子 42 抽样。按 18 类给出 555–556 条目标配额，类内按字符长度四分位和上游来源交替抽样，优先补当前占比低的来源及长度桶。某类候选不足时保留实际数量。

## 实测结果

| 项目 | 数量 |
| --- | ---: |
| Open Pool 主表 | 231,036 |
| Benchmarks Proxy | 834 |
| Gemini 3.7 隔离表 | 10,838 |
| A / B / C | 38,693 / 203,484 / 531 |
| 许可 allowed / restricted / unknown | 242,695 / 0 / 13 |
| A 级、许可允许且通过排除规则的去重候选 | 38,693 |
| 最终抽样 | 10,000 |
| 逐行排除或未抽中 | 232,708 |

入选样本覆盖 18 类，每类 555–556 条。每类来自 2–6 个上游数据集，共 8 个上游数据集，任何单个上游在一类中最多贡献 278 条。所有入选样本经 Open Pool 分发，Proxy 的 834 条均缺少满足 A 级要求的实际服务版本证据。1,294 条入选行的聚合返回 ID 为空，依据已明确记录的上游核验进入 A。C 级 531 条为 GLM-5.3-Flash 的本地量化衍生版本。各类的数量与字符长度分位数见[可信度明细](data_quality_tiers.csv)和[最终类别分布](final_class_distribution.csv)。

Open Pool 与 Proxy 两张主表各自无标准化答案重复，跨表共有 724 个相同答案。对官方训练集全量及其中固定的 540 条验证样本，完全重复和近重复均为 0。两张主表间有 208 个相同题干、23 对近似题干；Open Pool 和 Proxy 各自有 444 对和 12 对近似题干。最终 10,000 条中有 49 条缺少可用外部题干，全部入选行的官方题目重合状态仍为未确认。

- [高可信分布](high_confidence_distribution.csv) · [来源分布](source_distribution.csv) · [泄漏和重复统计](overlap_report.csv) · [近似题干指纹对](q3_near_prompt_pairs.csv)
- [逐行排除记录](exclusion_report.csv)通过审计 ID 和规范化文本哈希追溯，跨表同文本可用哈希关联。
- [数据清单](q3_data_manifest.json) · [最终 Parquet](../../data/external/processed/qwen001_external_train.parquet)

Q3 完成后停在数据准备阶段，等待人工验收。

相同题干跨模型复用组数为 Open Pool 15,562 组、Proxy 138 组。最终 Parquet 已复读。逐条对照原始记录的 ID、正文、标签和来源，校验 10,000 条全部通过，并核对排除清单与入选 ID 无交叉。
