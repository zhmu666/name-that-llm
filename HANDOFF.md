# Name That LLM 项目交接任务书

更新于 2026-12-02。项目根据回答正文识别 18 个候选生成模型，主指标为 Balanced Accuracy。当前交接点为 Q3。CPU 对照已有可复现结果，Qwen 路线已验证双卡训练及恢复，外部训练候选已构建。下一阶段负责把这些部件接成可比较的训练实验。

## 已完成阶段

| 阶段 | 已完成与验收证据 |
| --- | --- |
| EXP-001 | Word + Character TF-IDF、LinearSVC。固定折 BA 0.300000，公榜 0.296。[记录](experiments/EXP-001/README.md) |
| EXP-002 | 加入 64 项风格特征。最佳配置融合权重 0.1，五折 OOF BA 0.362637，对照 0.295590，公榜 0.343。[记录](experiments/EXP-002/README.md) |
| Q0 | 下载、盘点 Open Pool 和 Benchmarks Proxy。OpenRouter/OpenAI 数据不可访问，现有流程可用前两份来源复现。[记录](experiments/QWEN-001/README.md) |
| Q1 | Kaggle 双 T4 验证 Qwen3.5-9B 文本骨干、NF4、24 层、EOS 和 78 个 LoRA 目标。第 2 版 `Q1_ACCEPTANCE_PASS`。[记录](experiments/QWEN-001/q1_record.md) |
| Q2 | 八层分类模型完成 10 次双 T4 DDP 更新，重新加载后 logits 最大差为 0，峰值约 5.05 GiB/卡。短测 BA 0.05556，AMP 有四次重试，收敛与正式超参数仍待验证。[记录](experiments/QWEN-001/q2_record.md) |
| Q3 | 审计 242,708 条，筛得 38,693 条可用去重候选，种子 42 抽取 10,000 条，每类 555–556 条。官方答案重复检查为 0，官方题干重合未确认，上游筛选曾参考官方数据。[记录](experiments/QWEN-001/q3_record.md) |

EXP-001 的固定单折分数、EXP-002 的五折 OOF 和 Kaggle 公榜分数各有独立评估口径。新模型先在同一固定折复测，汇报时附训练数据、种子、切分和指标口径。

## 环境与数据接口

Windows 在项目根目录运行。安装 `requirements-cli.txt` 和 `requirements-baseline.txt`，然后用各自的 Kaggle 账号接受比赛规则、下载并解压比赛数据。官方训练表 `data/raw/train.csv` 字段为 `id,prompt_id,text,model`，测试表使用 `id,text`，提交文件的列与 `sample_submission.parquet` 对齐，保持 ID 顺序。获取命令见 [README](README.md)。

固定验证组和有序标签表读取 [EXP-001 对照记录](experiments/EXP-001/local-kaggle-parity-metrics.json)。用 30 个验证 `prompt_id` 划分 2,159 条训练和 540 条验证。任何新训练任务都从该记录读取标签顺序并检查训练 CSV 哈希。

Git 仓库主要提供代码、Notebook 和汇总记录。原始数据、处理后外部 Parquet、逐行排除导出、模型权重、私有 Notebook 源副本和运行日志由有访问权限的成员从原来源获取或按记录重建。Kaggle 凭据使用各自的本地配置。Q3 输入文件名、哈希和列见 [数据清单](experiments/QWEN-001/q3_data_manifest.json)，用 `python -B src/qwen/build_q3_data.py` 重建。运行时版本见清单。

## 代码接口

| 入口 | 输入和输出 |
| --- | --- |
| [src/baseline.py](src/baseline.py) | `python src/baseline.py --data data/raw --output outputs/EXP-001-repro`。产出固定折指标和提交格式预览。 |
| [src/exp002.py](src/exp002.py) | `python src/exp002.py --data data/raw --output outputs/EXP-002-repro`。产出固定配置的五折 OOF 记录及本地预测。 |
| [Q1 验收脚本](experiments/QWEN-001/q1_acceptance.py) | Kaggle 双 T4，挂载指定 PyTorch fp16 V1 与官方比赛数据。可传 `--model-dir`、`--test-csv`，验收标记为 `Q1_ACCEPTANCE_PASS`。 |
| [Q2 数据模块](experiments/QWEN-001/q2_data.py) | `load_split(manifest, train_csv)` 返回训练、验证和标签表。 `Answers` 单条返回 token IDs 和标签 ID。`collate(examples)` 动态右补齐，输出 `input_ids, attention_mask, labels`。 |
| [Q2 模型模块](experiments/QWEN-001/q2_model.py) | `load_backbone(model_dir, rank)` 构造 NF4 骨干。`QwenClassifier(backbone, device)` 接收形状 `[B,T]` 的 token 和 mask，输出 `[B,18]` logits。正文最多 447 token，加 EOS 248044 后最长 448。读出第 2、4、6、8、12、16、20、24 层，独立 LayerNorm 后拼接。 |
| [Q2 训练入口](experiments/QWEN-001/q2_train.py) | `torchrun --standalone --nproc-per-node=2 q2_train.py --manifest <EXP001指标JSON> --output <新目录>`。可传 `--model-dir`、`--train-csv`、`--resume`。固定 10 步，产出结果 JSON 与轻量检查点。恢复须使用相同模型配置、标签映射和基础权重。 |
| [Q3 构建入口](src/qwen/build_q3_data.py) | 从本地原始目录和 EXP-001 记录生成 `data/external/processed/qwen001_external_train.parquet`。核心列为 `text,model,label_id,source,source_dataset,served_model,prompt_id,text_length,quality_tier,license_status`，按 `audit_id` 追溯。 |

## 后续任务与验收

| 顺序 | 建议分工 | 实现任务 | 完成标准 |
| --- | --- | --- | --- |
| 1 | 同学负责数据接入，维护者复核 | 新建训练入口，接入官方训练折与 Q3 Parquet。校验 SHA-256、官方标签 ID、质量与许可。固定官方验证集，记录 Q3 题干未确认的风险。 | 数据读入核对通过，训练、验证边界可复现，能输出数据来源与标签供审核。 |
| 2 | 维护者负责训练，同学复核指标 | 先做官方训练折训练对照，再做外部预训练后接官方训练折微调。冻结 Q2 骨干与分类接口，小规模对比学习率、GradScaler 起点和训练预算。 | 同口径记录 BA、各类召回、每步 loss、溢出和检查点。报告外部数据增益及局限，保留完整可复现配置。 |
| 3 | 同学负责推理集成，维护者评审 | 从轻量检查点恢复，按官方测试 ID 生成预测和提交格式预览。在双 T4 环境验证推理与文件格式。 | 恢复结果可复核，输出通过列名、标签和 ID 顺序检查。完成结果评审后再决定是否正式提交。 |

建议按任务开分支，通过 PR 合并。首次接手先复跑一个 CPU 对照并核对固定切分，再进入 GPU 实验。PR 说明应包含数据或模型配置变化、产物路径、验证结果，以及已知限制。
