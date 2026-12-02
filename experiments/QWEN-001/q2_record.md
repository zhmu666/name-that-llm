# QWEN-001 / Q2 双 T4 短训练

2026-11-20。[私有 Kaggle Q2 Notebook](https://www.kaggle.com/code/fariolgregg/name-that-llm-qwen001-q2-20261120) 使用 Q1 验收过的模型输入和官方比赛数据。Q1 Notebook 独立保留。

## 实现与复现

- [模型](q2_model.py)沿用 Q1 checkpoint 映射、24 层 NF4 FP16 文本骨干、78 处 rank 16 LoRA。按物理 decoder 层号从第 2、4、6、8、12、16、20、24 层取得 EOS 向量。其中第 24 层为最终 RMSNorm 前的 decoder 输出。每个向量经过独立 LayerNorm，拼接为 32768 维，经 Dropout 0.1 和 18 类线性层输出 logits。
- [数据](q2_data.py)检查官方训练 CSV 哈希，使用 EXP-001 持久化的 30 个验证 prompt 及有序标签表。本地确认 2,159 条训练样本、540 条验证样本，每侧覆盖 18 类。正文截断到 447 token，再显式追加 248044。动态右填充通过 attention mask 定位 EOS。
- [训练入口](q2_train.py)使用 NCCL DDP，每卡一个进程、每卡 batch 1、累积 8 次、全局 batch 16。使用非重入 checkpoint、FP16 GradScaler、AdamW，LoRA 学习率 1e-4，归一化和分类头 1e-3。完成十个真实优化器更新后在固定验证集上评估。保留每步耗时和每卡峰值。
- 检查点记录 LoRA、归一化层、分类头、标签、配置、优化器、GradScaler、随机数和进度。训练后删除原模型对象，逐卡重新加载骨干及检查点，比较相同验证样本的 eval logits。恢复入口接受 `--resume`，更新进度及采样位置来源于检查点。检查点不包含基础模型权重。
- [第 1 版上传产物](cloud_runs/q2-20261120-v1/upload/q2.ipynb)使用 Kaggle CLI 2.2.5 和 `--accelerator NvidiaTeslaT4`。Notebook 用两进程 torchrun 执行脚本，若缺少 BitsAndBytes 只安装 Q1 验证过的 0.49.2 wheel。

## 云端结果

第 1 版两张 T4 均通过 `FUSION_HEAD_PADDING_PASS`，随后在首次反向传播触发 `CheckpointError`。原始 EOS hook 在 checkpoint 的前向内执行索引，重算时 hook 已移除，保存的张量数因此不一致。[第 1 版完整云端日志](cloud_runs/q2-20261120-v1/kernel.log) · [训练日志](cloud_runs/q2-20261120-v1/output/q2_train.log)

第 2 版仅将 EOS 索引移到骨干前向之后，hook 只记录已有 decoder 输出，保留相同的梯度通路和配置。[第 2 版 Notebook](cloud_runs/q2-20261120-v2/upload/q2.ipynb)。Kaggle 状态为 `COMPLETE`，训练进程退出码 0，输出 `Q2_ACCEPTANCE_PASS`。


| 检查 | 第 2 版实测 |
| --- | --- |
| 八层特征融合、EOS、动态右填充、18 类分类头 | PASS，两卡均通过 |
| 反向传播 | PASS，首步 LoRA / LayerNorm / 分类头梯度范数为 1.50071 / 0.25297 / 54.1487，两卡梯度 SHA-256 一致 |
| DDP 和参数更新 | PASS，两个 NCCL rank 各完成 80 次 microbatch、共同完成十次真实更新。三组可训练参数均更新，基础模型保持冻结 |
| FP16 | 四次溢出触发重试，GradScaler 从 128 降至 8。十个成功更新的 loss 均有限，首步 3.003723，末步 16.585583 |
| 显存 | GPU 0 / 1 峰值分配 5.039 / 5.046 GiB，峰值保留 5.182 / 5.178 GiB，无 OOM |
| 速度 | 更新耗时合计 96.29 秒，平均 9.63 秒/步，中位数 7.37 秒/步，约 1.66 样本/秒。包含溢出重试，不含模型加载和验证 |
| 固定验证集 | 540 条，Balanced Accuracy 和 Accuracy 均为 0.05556 |
| 检查点恢复 | PASS，两卡重新加载基础模型和训练产物后，同一输入的 eval logits 最大绝对差为 0。下载的检查点通过 ZIP CRC 校验 |

检查点共 142,574,675 字节，SHA-256 为 `ae9e20744bc9b3b23438f4ad74647e61ff08bcb9fec8d35bda8dbb006e5183fd`。挂载目录为 `/kaggle/input/models/arthurchariyasathian/qwen3-5-9b/pytorch/fp16/1`。

[完整云端日志](cloud_runs/q2-20261120-v2/kernel.log) · [训练日志](cloud_runs/q2-20261120-v2/output/q2_train.log) · [验收 JSON](cloud_runs/q2-20261120-v2/output/q2_result.json) · [检查点](cloud_runs/q2-20261120-v2/output/q2_checkpoint.pt)

工程路径已具备启动后续训练的条件。十步短测的验证分数与均匀随机的期望一致，且出现四次 FP16 溢出，因此稳定收敛和正式训练超参数仍待验收。当前停在 Q2。
