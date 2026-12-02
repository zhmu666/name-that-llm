# 外部数据审计

## 获取和范围

2026-11-19 使用项目 Kaggle CLI 下载指定公开资源。Open Pool 原始 ZIP 已保留并通过 CRC 校验，解压含 32 个文件，另有本地下载的元数据。Proxy ZIP 含 CSV 与 README 两个文件，另有元数据。OpenRouter/OpenAI 的 ListDatasetFiles 和 GetDatasetMetadata 返回 403，下载未成功。此错误仅表明指定资源对当前请求不可访问，无法据此认定具体是私有、撤下还是账号权限问题。

清单中的每个表格均已读取，字段类型和空值计数见 audit_details.json 的 schemas。主样本范围为 ntl_open_pool.parquet 的 231,036 行及 ntl_proxy_generations.csv 的 834 行。prompts.parquet 的 17,671 行是提示表，gemini37_unverified.parquet 的 10,838 行是隔离候选，其他 CSV 为辅助统计或移除记录，均未加入主表样本数。

## 标签、字段和质量

主表 model 均与官方 18 类精确一致，没有名称相似映射。Open Pool 覆盖 18 类，Proxy 覆盖 8 类。Proxy 的 model_slug 是请求路由标识，无法单独证明服务端实际模型版本。request、bank、prompt_id 提供提示来源，setting、finish_reason 和 single_paragraph 描述生成条件和质量，逐值数量见 source_distribution.csv。

Open Pool 用 source_dataset/source_file/source_license 标记来源，lab 表示模型厂商，prompt_group/prompt_canon 提供提示分组，gen_route/gen_served_model 提供路由证据。145,566 条 gen_served_model 为空，101,876 条 gen_reasoning 为 unknown。空字符串不计入 Arrow null，报告同时保留二者区别。主表没有空白 text。字符长度 Open Pool 最小/中位/95分位/最大为 187/682/1448/2169，Proxy 为 227/642.5/1446.35/1875。

Open Pool 的 gen_served_model 不应仅按后缀自动转换成官方标签。即使 model 字段合法，缺失服务版本、代理路由、量化来源及上游服务检查 unknown 的记录仍为待审核。source_protocol.csv 的 served_model_check、route、post_processing、evidence 提供逐源依据。gemini37_unverified.parquet 继续隔离。

## 许可和来源

Open Pool 整体声明 CC-BY-SA-4.0。sources.csv 的 66 个来源含 CC BY 4.0、CC BY-SA 4.0、CC0，部分来源仅在 README 声明许可，Kaggle 许可字段未设置。聚合许可不能替代逐源核对。source_protocol.csv 记录生成路由、采样、后处理和检查依据，其中存在 unknown 和混合协议。

Proxy 整体声明 CC BY 4.0。README 将 bank=sy 指向 seyitkaangunes 的提示库，bank=pv 指向 prvsiyan 的提示库。应保留两者署名和上游许可证证据。数据集自述来自 Kaggle Benchmarks Proxy，实际服务版本仍应审阅，不能仅凭请求 slug 确认。

Open Pool 描述披露使用官方训练数据训练判别器来筛选部分外部记录，style_score、match_weight 和 fidelity 表也依赖官方训练数据。因此即使不存在文本重复，外部池的构建已受官方训练数据影响，后续固定验证分数可能偏乐观，应单独记录该选择过程。

## 重复和泄漏

标准化采用 Unicode NFKC、连续空白折叠、首尾去空白，保留大小写，随后 SHA-256。两份主表各自的重复均为 0。跨表共享 724 个唯一文本，231,870 条原始记录去重后为 231,146 条。18 类按标签去重统计见 class_coverage.csv。

两份主表与官方 train.csv 的完全重复均为 0，与 EXP-001 已保存的 30 个验证提示组对应的 540 条样本重复也均为 0。验证集来自既有 local-kaggle-parity-metrics.json 的 validation_groups，没有重新生成划分。

Open Pool 的 flag_near_train_prompt、flag_train_prompt_regen、flag_gemini37_routing_risk 全为 False。max_cos_train 最大 0.3，max_sim_train_prompt 最大 0.4，这些是上游指标，不能解释为独立的无泄漏证明。flag_kb_proxy=True 共 87,963 条，flag_kb_proxy_after_ruling=True 共 21,154 条，须结合比赛规则和实际服务身份审核。隔离及移除表的结构已审计，其重复没有纳入主表统计。本阶段未进行近重复搜索。

## 结论

全部 18 类已有候选数据，最少两类为 Gemini 3.7 和 Qwen3.8。可靠版本证据、混合许可、代理生成条件及训练数据驱动筛选仍是主要质量问题。缺失数据集和官方 Kaggle 9B 资源尚未解决，Q0 未全部验收。
