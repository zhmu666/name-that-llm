# QWEN-001 / Q0

两份指定数据下载成功，OpenRouter/OpenAI 指定资源的文件列表、元数据及下载均返回 403 Forbidden。全部三份获取的验收条件尚未满足。没有采用替代来源。

- [数据审计](data_audit.md)
- [文件、字节数、SHA-256 与时间](dataset_inventory.csv)
- [18 类覆盖和缺口](missing_classes.md)
- [模型资源](model_resource.md)

复现统计可运行 `.\.venv\Scripts\python.exe scripts/audit_qwen001.py`。脚本只读取已下载数据，更新本目录审计产物。原始 ZIP 保留在各自数据目录。时间使用 UTC，清单记录本地落盘完成时间和审计时间，ZIP 内解压文件的落盘时间不是上游创建时间。

来源元数据保存在各数据目录的 dataset-metadata.json。Open Pool 描述及 Proxy README 已阅读。上游许可和实际服务版本仍需逐源审核。Q0 指定外部数据源仍有访问缺口。

## Q1 环境和模型加载

用户已提供 Kaggle 社区发布的 9B 输入用于 Q1。挂载信息、GPU 实跑步骤和验收状态见 [Q1 实验记录](q1_record.md)。依赖和模型结构见 [Q1 兼容性报告](q1_compatibility.md)。
