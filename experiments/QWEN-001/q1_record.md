# QWEN-001 / Q1 实验记录

2026-11-20。Kaggle 双 T4 云端验收已通过，第 2 版输出 `Q1_ACCEPTANCE_PASS`，验收进程退出码为 0。用户已在 Kaggle Notebook 添加 Arthur Chariyasathian 发布的 `qwen3-5-9b`、PyTorch、fp16、V1，实际挂载路径由诊断记录。Q0 的官方模型查找及外部数据审计属于上一阶段；Q1 使用比赛公开预览中的一条真实文本，无需外部训练数据。

## 在 Kaggle 网页执行

使用 [Q1 单脚本执行说明](q1_kaggle.md)运行 [q1_acceptance.py](q1_acceptance.py)。上一版入口 [q1_diagnose.py](q1_diagnose.py) 和 [q1_smoke.py](q1_smoke.py) 已保留。集成版沿用原有加载和取层方案，LoRA 配置为 rank 16、alpha 32、dropout 0.05，两次前向均使用 eval 模式。

## 验收记录

| 检查 | 成功标准 | 实测 |
| --- | --- | --- |
| 环境 | 双 T4，均能运行 FP16 和 NF4 CUDA 算子。记录版本、显存、原生 BF16 状态及模型挂载路径 | PASS · Tesla T4 ×2，每张 14.56 GiB，FP16 与 NF4 探针均通过，原生 BF16 不支持 |
| 加载 | 仅选定 GPU 上的 24 层文本骨干，18 个 linear attention、6 个 full attention，所需参数完整；目标权重经过 NF4 双重量化 | PASS · GPU 0 加载 24 层，18 个 DeltaNet 和 6 个 full attention 块 |
| 显存 | 记录加载前、加载后、基础前向后和 LoRA 前向后的 allocation、reserve、peak 及设备空闲值，并记录模型加载和两次前向时间 | 加载 63.90 s。基础前向 5.05 s，LoRA 前向 0.17 s（两者包含 hook）。加载后分配 4.40 GiB，最终峰值分配 4.52 GiB |
| 前向 | 比赛预览样本，显式追加 EOS 248044。确认 1–24 层按序执行，第 8 / 16 / 24 层 EOS 向量均为有限的 `(1, 4096)` | PASS · 60 tokens，EOS 248044 位于索引 59，三层特征均为有限的 `(1, 4096)` |
| LoRA | 78 处匹配模块，rank 16、alpha 32、dropout 0.05，156 个可训练矩阵，基础参数冻结，完成一次挂载后的前向 | PASS · 78 个模块，156 个可训练张量，挂载后前向通过 |
| Q1 | GPU、MODEL、HIDDEN_STATES、LORA 四项均 PASS，最终输出 `Q1_ACCEPTANCE_PASS` | PASS · Kaggle `COMPLETE`，脚本 `Q1_ACCEPTANCE_PASS` |

本次测试为两次无梯度前向，使用最长 128 token 的单条输入。训练梯度、18 类分类头、验证集指标以及提交文件均属于后续阶段。

本地已检查两个脚本的命令行入口、官方 `data/raw/test.csv` 的样本读取，以及缺失挂载时报错退出。GPU 环境和加载断言以 Kaggle 日志为准。

集成版已在本地验证官方预览 CSV 读取、模拟通过与失败的最终标记，以及缺少 PyTorch 时输出失败原因并以状态码 1 退出。

## 云端运行记录

私有 [Kaggle Q1 Notebook](https://www.kaggle.com/code/fariolgregg/name-that-llm-qwen001-q1-20261120-160141) 复用原 Notebook 核实过的模型资源引用，并挂载官方比赛数据。使用 Kaggle CLI 2.2.5 和已确认的 `fariolgregg` 账号启动。实际模型目录为 `/kaggle/input/models/arthurchariyasathian/qwen3-5-9b/pytorch/fp16/1`。

- 第 1 版已完成 Notebook 执行。两张 T4 的 FP16 检查通过，因缺少 BitsAndBytes，Q1 退出码为 1。[完整日志](cloud_runs/q1-20261120-160141-916/kernel.log) · [验收输出](cloud_runs/q1-20261120-160141-916/output/q1_acceptance.log)
- 第 2 版启用 Internet，仅补装 `bitsandbytes==0.49.2` 的二进制 wheel。保留 Python 3.13.16、PyTorch 2.11.0+cu130、Transformers 5.20.2、Accelerate 1.15.0、PEFT 0.21.2，验收脚本与本地 SHA-256 一致。DeltaNet 使用 PyTorch fallback 完成前向。[完整日志](cloud_runs/q1-20261120-160141-v2/kernel.log) · [验收输出](cloud_runs/q1-20261120-160141-v2/output/q1_acceptance.log) · [进程结果](cloud_runs/q1-20261120-160141-v2/output/q1_result.json)

基础前向为该进程首次前向，耗时和后续 LoRA 前向包含不同的初始化开销。
