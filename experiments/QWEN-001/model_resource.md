# Qwen3.5-9B 模型资源

2026-11-19 通过 Kaggle CLI 读取官方 `qwen-lm/qwen-3-5` 模型元数据。当前列出的 Transformers 变体为 122B-A10B、27B、35B-A3B、35B-A3B-Base、397B-A17B、397B-A17B-FP8，**未列出 9B**。因此当前无法给出符合要求的官方 Kaggle 9B 输入版本。

官方 Hugging Face 仓库为 [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B)。已核对提交 `c202236235762e1c871ad0ccb60c8ee5ba337b9a`，Apache-2.0 许可证，Transformers 格式。文件包括 `config.json`、`tokenizer.json`、`tokenizer_config.json`、`chat_template.jinja`、`model.safetensors.index.json` 和 4 个 Safetensors 权重分片。完整清单见 `hf-model-metadata.json`。

配置声明 `Qwen3_5ForConditionalGeneration`，顶层类型 `qwen3_5`，文本配置 `qwen3_5_text`，32 层、隐藏维度 4096、bfloat16。这是包含视觉编码器的模型，后续加载方式须按实际配置验证。

后续在 Notebook 的 Add Input → Models 中打开官方 [Qwen 3.5 页面](https://www.kaggle.com/models/qwen-lm/qwen-3-5)，仅在出现准确的 `Qwen3.5-9B` Transformers 变体后选择，核对分片和索引，再记录版本。当前输入名称、版本号与实际挂载路径均为 **待人工添加后填写**，不能根据其他变体推断。

本地仅保存了元数据，未下载权重。当前模型输入资源缺口阻止直接按指定官方 Kaggle 9B 资源进入 Q1。
