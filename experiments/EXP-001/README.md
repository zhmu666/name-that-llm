# EXP-001 · TF-IDF Word+Character LinearSVC

数据来自 Name That LLM 官方 ZIP。原始 CSV 和 Parquet 与 ZIP 逐字节一致。[本地复跑指标](local-kaggle-parity-metrics.json)记录了训练集和测试预览的 SHA-256、依赖版本、特征与分类器参数及固定验证组。

验证使用 StratifiedGroupKFold 的第一折（5 折，shuffle=True，random_state=42），按 prompt_id 分组。训练折 2,159 条、120 个提示，验证折 540 条、30 个提示。两侧各覆盖 18 类，无提示重叠。模型仅使用 text。

本地与 Kaggle CPU 的 Balanced Accuracy 和 Accuracy 均为 **0.300000**。本地复跑耗时约 25.8 秒，云端流程耗时约 17.5 秒。对齐依赖后，固定验证组、分类指标、混淆矩阵和 3 行预览预测均一致。Parquet 已回读并验证列名、ID 顺序和标签。

- [18 类 Precision、Recall、F1 和 Support](classification-report-fixed-fold.csv)
- [混淆矩阵](confusion-matrix-fixed-fold.csv)，行是真实类别，列是预测类别
- [Kaggle 第 1 版运行指标](kaggle-v1-metrics.json)
- [Kaggle 私有 CPU Notebook，第 1 版](https://www.kaggle.com/code/fariolgregg/name-that-llm-exp-001-tfidf-linearsvc)
- [正式提交记录](submission.json)，Reference **58507064**，状态 **COMPLETE**，Public Leaderboard Score **0.296**

初次本地运行使用 scikit-learn 1.9.1，相同分组配置产生了不同的第一折。该次 Balanced Accuracy 为 0.272350，结果保留在 [初跑指标](local-metrics.json)、[初跑分类报告](classification-report.csv)和[初跑混淆矩阵](confusion-matrix.csv)。随后将本地依赖固定到云端版本，使用相同参数重新运行。
