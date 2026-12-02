# Name That LLM

[Kaggle 比赛](https://www.kaggle.com/competitions/name-that-llm)：识别文本由 18 个候选模型中的哪一个生成，指标为 Balanced Accuracy。

## Windows / PowerShell

在项目根目录运行。直接调用虚拟环境中的可执行文件，无需激活环境或改动系统 PATH。VS Code 可选择 `.venv\Scripts\python.exe` 作为解释器。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-cli.txt
.\.venv\Scripts\kaggle.exe --version
.\.venv\Scripts\kaggle.exe --help
```

首次使用时运行 `.\.venv\Scripts\kaggle.exe auth login`，在浏览器中确认账号并完成授权。参见 [Kaggle CLI 2.2.5 认证文档](https://github.com/Kaggle/kaggle-cli/blob/v2.2.5/docs/README.md#authentication)。凭据保留在个人配置中，不写入项目、日志或会话。若 Kaggle 要求加入比赛或接受规则，请在比赛网页上阅读并自行确认。

```powershell
.\.venv\Scripts\kaggle.exe competitions files name-that-llm
.\.venv\Scripts\kaggle.exe competitions download name-that-llm --path .\data\raw
```

下载前确认目标位置没有同名文件。保留官方 ZIP 并解压到 `data/raw/`，核对线上文件清单、归档成员及可读性。CSV 可用 Python 标准库 `csv` 读取。检查 Parquet 时可在虚拟环境中运行 `.\.venv\Scripts\python.exe -m pip install pyarrow==26.0.1`。

官方数据已通过 ZIP CRC 校验。训练集有 2,699 行，覆盖 150 个提示和 18 个模型。测试预览及提交模板各有 3 行，ID 一致。Kaggle 评分时会用约 4,000 条隐藏测试文本重新运行 Notebook。参见 [比赛数据说明](https://www.kaggle.com/competitions/name-that-llm/data)。

若收到 401，检查授权或凭据是否失效；若收到 403，检查账号、参赛规则和比赛权限；若 CLI 拒绝参数，用对应子命令的 `--help` 核对语法。

## 目录

| 路径 | 用途 |
| --- | --- |
| `data/raw/` | 官方原始数据和下载归档 |
| `data/processed/` | 预处理产物 |
| `src/` | 数据处理、特征工程、训练和预测代码 |
| `notebooks/` | 本地实验 Notebook |
| `kaggle/` | Kaggle Notebook 和元数据 |
| `experiments/` | 实验配置、结果和记录 |
| `scripts/` | 自动运行及提交脚本 |
| `checkpoints/` | 权重和训练断点 |

## EXP-001：TF-IDF + LinearSVC

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-baseline.txt
.\.venv\Scripts\python.exe src/baseline.py --output outputs/EXP-001-local
.\.venv\Scripts\python.exe scripts/build_baseline_notebook.py
```

验证使用按 `prompt_id` 分组的分层五折中的第一折。两个向量器只在训练折拟合。最终预测使用全量训练重新拟合的模型。每次本地运行使用新的输出目录，保留指标和提交文件。

`scripts/build_baseline_notebook.py` 将本地实现嵌入 `kaggle/baseline.ipynb`。Kaggle 运行使用比赛输入、CPU 和预装库，并将预测写入 `/kaggle/working/submission.parquet`。实验配置和结果保存在 `experiments/EXP-001/`。

协作入口见[项目交接任务书](HANDOFF.md)。
