# QWEN-001 / Q1 模型兼容性

## 架构与加载

- 已按 Transformers 5.3.0 的发布源码核对 `Qwen3_5TextConfig`、`Qwen3_5TextModel`、`from_pretrained(key_mapping=...)` 和加载报告接口。Kaggle 预装版本先运行集成验收脚本。仅凭版本号或能读取 JSON 无法判定整条加载路径通过。[模型源码](https://github.com/huggingface/transformers/blob/v5.3.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py) · [加载源码](https://github.com/huggingface/transformers/blob/v5.3.0/src/transformers/modeling_utils.py)
- 挂载件声明 `Qwen3_5ForConditionalGeneration`。测试在构造前将嵌套的 text config 深度设为 24，同步截断 `layer_types`，以原索引分片直接加载 `Qwen3_5TextModel`。将 `model.language_model.` 前缀映射到文本骨干的根。运行时检查缺失、尺寸不符、转换错误和未预期的多余键。允许跳过视觉塔、LM head、MTP 和原第 25–32 层。最后 RMSNorm 沿用原文本分支权重。[官方配置](https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/config.json) · [官方权重索引](https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/model.safetensors.index.json)
- 前 24 层包含 18 个 Gated DeltaNet 和 6 个 full attention 块。测试以 1-based 编号在第 8、16、24 层挂钩，读取 decoder block 输出的 EOS 向量，每层形状为 `(1, 4096)`，并单独检查最终 RMSNorm 后的 `last_hidden_state`。选层用于 Q1 验证接口，融合方式留给训练阶段。[模型源码](https://github.com/huggingface/transformers/blob/v5.3.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py)
- 官方 tokenizer 的默认 EOS 是 `<|im_end|>`（248046），而模型文本配置的 EOS 是 `<|endoftext|>`（248044）。脚本打印挂载件的实际 tokenizer EOS、核对这两个 token 的 ID，并按文本配置显式追加 248044。该 ID 在官方 tokenizer 中也是 pad token，所以使用最后一个有效位置及显式 attention mask 读出。[Tokenizer 配置](https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/tokenizer_config.json)
- LoRA 选择每个 full attention 块的 `q_proj/k_proj/v_proj/o_proj`，以及每个 DeltaNet 块的 `in_proj_qkv/in_proj_z/out_proj`，总计 78 处。DeltaNet 还有 `in_proj_a/in_proj_b` 两个门控投影。Q1 将它们和 MLP 留在基础模型中，覆盖两种注意力的主要投影路径。PEFT 以完整模块名注入 rank 16，检查冻结状态和注入前后 EOS 输出是否有效。集成版使用 alpha 32 和 dropout 0.05。[模型源码](https://github.com/huggingface/transformers/blob/v5.3.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py) · [PEFT 注入接口](https://huggingface.co/docs/peft/en/developer_guides/low_level_api)

## CUDA 和依赖策略

T4 的计算能力是 7.5，符合 NF4 的硬件要求。Q1 使用 FP16 计算和 NF4 双重量化，每张 GPU 先执行小矩阵探针。加载和前向默认放在 GPU 0，GPU 1 同样要通过探针。本次单卡放置用来测量完整 24 层文本骨干的显存，双卡训练策略和批大小的显存预算待后续验证。模型的全注意力使用 PyTorch SDPA。DeltaNet 上游实现提供 PyTorch fallback，短序列测试可接受对应提示。[BitsAndBytes 安装与 CUDA wheel 支持](https://huggingface.co/docs/bitsandbytes/v0.49.2/en/installation) · [DeltaNet 实现](https://github.com/huggingface/transformers/blob/v5.3.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py)

先保留 Kaggle 的 Python、PyTorch 和 CUDA。诊断通过就直接运行，无须安装依赖。若失败且指向 Qwen3.5 类、PEFT 或量化依赖，候选回退组合如下。它以已核对的发布源码为基础，尚待 Kaggle 实跑验证。Tokenizer、Safetensors 和 Hub 等传递依赖由 resolver 检查。

```python
%pip install --dry-run "transformers==5.3.0" "accelerate==1.12.0" "bitsandbytes==0.49.2" "peft==0.18.1"
```

只有 dry run 与当前 Python、PyTorch、CUDA wheel 和 Kaggle 预装依赖相容时，才移除 `--dry-run`，安装缺失或不兼容包所需的固定版本。若 resolver 要更换 PyTorch 或 CUDA，或者 NF4 探针报 CUDA kernel 错，先根据诊断中的 PyTorch CUDA 版本核对 wheel 的支持范围。安装后重启内核，运行 `%pip check`，再重新运行集成验收脚本。包安装需要 Notebook 可访问软件包源或已有兼容 wheels。 [PEFT v0.18.1](https://github.com/huggingface/peft/releases/tag/v0.18.1) · [Accelerate v1.12.0](https://github.com/huggingface/accelerate/releases/tag/v1.12.0)
