# 在 Kaggle 运行 Q1

1. 打开已添加 Arthur Chariyasathian 的 Qwen3.5-9B PyTorch fp16 V1 模型的 Notebook，确认 Input 中也挂载了 Name That LLM 比赛数据。在设置中选择 **GPU T4 x2**。
2. 新建一个代码单元。将下一行作为单元首行，紧接着粘贴 [q1_acceptance.py](q1_acceptance.py) 的全部源码并运行。

   ```python
   %%writefile /kaggle/working/q1_acceptance.py
   ```

3. 在另一个代码单元运行。

   ```python
   %run /kaggle/working/q1_acceptance.py
   ```

   自动发现失败时，使用 Input 面板中的实际路径。

   ```python
   %run /kaggle/working/q1_acceptance.py --model-dir "/kaggle/input/.../模型目录" --test-csv "/kaggle/input/.../test.csv"
   ```

4. 保存输出。四项检查通过时，最后一行是 `Q1_ACCEPTANCE_PASS`。如果是 `Q1_ACCEPTANCE_FAIL`，按失败项的 `Next step` 处理并保留原始日志。依赖或 CUDA wheel 不兼容时，先查 [兼容性报告](q1_compatibility.md)。

两张卡均执行算子探针。模型和两次短前向默认使用 GPU 0，可传 `--gpu 1` 测试另一张卡。
