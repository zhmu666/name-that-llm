# EXP-002 · 文本风格特征增强

使用项目现有 `.venv` 和 `requirements-baseline.txt` 固定的依赖。在项目根目录运行以下命令，结果写入新的目录。

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
.\.venv\Scripts\python.exe src/exp002.py --output outputs/EXP-002-repro --jobs 5
```

五组实验共用 StratifiedGroupKFold 的 5 折，开启 shuffle，随机种子为 42，按 `prompt_id` 分组。每折有 120 个训练提示和 30 个验证提示，两侧均覆盖 18 类。四折各有 540 条验证样本，另一折有 539 条。全部 2,699 行各获得一次 OOF 预测。第一折的提示组及 EXP-002-C 的 Balanced Accuracy 与 EXP-001 固定折记录一致。

Word 和 Character TF-IDF 沿用 EXP-001。风格特征为 64 项确定性数值。每折仅用训练折拟合向量器与 StandardScaler。向量器输出 float32，风格块标准化后乘以显式权重，再用 CSR 矩阵拼接。Word 和 Character 块权重均为 1。纯风格模型使用标准化后的风格块。

正式比较固定 C=1，权重为 0.1、0.25 和 0.5。提交门槛为 OOF Balanced Accuracy 至少提高 0.005、至少赢 3 折且五折均值提高。三个权重共用五折，因此选中配置的 OOF 分数带有选择偏差。逐折标准差为总体标准差。分配置耗时为各折预处理、拟合和预测之和。

先前启动的 1.0、2.0 及 C 探索在缩小范围前已完成，输出保留于 `prior-search/`，正式选择只使用上述三种权重。原运行的汇总写入遇到 NumPy 整数序列化错误。逐配置指标及预测文件完整，直接恢复汇总，代码已修正类型转换。

每个配置的 JSON 包含 18 类 Precision、Recall、F1、Support、混淆矩阵以及收敛状态。矩阵行是真实类别，列是预测类别，顺序见 `config.json`。对应 OOF CSV 记录原始 ID、折号、真实标签和预测。

- [风格特征说明](features.md)
- [实验配置、训练数据 SHA-256、验证组和覆盖](config.json)
- [逐样本折号](fold-assignments.csv)
- [五折分数和汇总指标](summary.csv)
- [最终模型参数](selection.json)
- [18 类分类报告](classification-report.csv)
- [最终配置混淆矩阵](confusion-matrix.csv)

| 配置 | OOF BA | 折均值 | 折标准差 |
| --- | ---: | ---: | ---: |
| A · Word | 0.261136 | 0.261137 | 0.015973 |
| B · Character | 0.284114 | 0.284100 | 0.008229 |
| C · TF-IDF 对照 | 0.295590 | 0.295594 | 0.013191 |
| D · 纯风格 | 0.276346 | 0.276373 | 0.013875 |
| E · 权重 0.1 | 0.362637 | 0.362644 | 0.010898 |
| E · 权重 0.25 | 0.354492 | 0.354508 | 0.011569 |
| E · 权重 0.5 | 0.357825 | 0.357829 | 0.015081 |

字符特征比词特征高 2.30 个百分点，拼接进一步提高分数。纯风格具备单独的分类信号，但五折均触及 5,000 次迭代上限。三个正式融合配置的五折均顺利收敛且全部超过对照。权重 0.1 的 OOF BA 最高，折间波动最小，比对照高 6.70 个百分点，OOF Accuracy 为 0.362727。

按五折标准化特征系数的类别 RMS，平均词长、破折号频率与计数、逗号频率和句号频率较突出。这一排名受特征相关性影响，可以作为下一轮按特征组消融的线索。双向误判最多的是 Gemini 3.7 Flash 和 3.8 Flash（90 次）、Gemini 3.6 Flash 和 3.7 Flash（59 次），以及 GLM-5.3 和 GLM-5.3-Flash（53 次）。

正式提交使用全量 2,699 条训练样本，并动态按测试 ID 顺序生成预测。云端 3 行预览 Parquet 与本地输出一致。[Kaggle Notebook 第 1 版](https://www.kaggle.com/code/fariolgregg/name-that-llm-exp-002-stylometric) 使用 CPU，关闭 Internet。[提交 58508776](submission.json) 已完成评分，公榜分数为 **0.343**，比 EXP-001 高 **0.047**。
