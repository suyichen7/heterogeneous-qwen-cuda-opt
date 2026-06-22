# 基于 RTX 4060 Ti 16GB 的异构计算基础性能分析与 Qwen2.5-1.5B-Instruct 推理优化实验

本项目是《异构计算》课程实验项目，面向 Windows 11 + NVIDIA GeForce RTX 4060 Ti 16GB 平台，围绕 CUDA、PyTorch、Transformers 和自定义 CUDA 算子完成一套“基础异构计算实验 + 实际应用 + 底层算子补充实验”的完整实验流程。

项目代码包含环境检查、基础异构计算 benchmark、Qwen 本地推理、CUDA 底层算子补充实验、可视化图表生成和报告生成脚本。

## 项目结构

```text
llm_cuda_optimization/
+-- cuda_ext/                  # RMSNorm CUDA/C++ 实现与独立编译脚本
+-- data/                      # 公开数据集抽取后的 prompts.jsonl
+-- report/                    # 本地生成的实验报告
+-- results/                   # 本地生成的 CSV、环境信息和图表
|   +-- plots/
+-- scripts/                   # 一键运行脚本
+-- src/                       # 实验主代码
+-- EXPERIMENT_DESIGN.md       # 实验设计说明
+-- RESULTS_SUMMARY.md         # 实验结果摘要
+-- requirements.txt
+-- README.md
```

## 实验内容

### 1. 环境与平台检查

`src/collect_env.py` 会记录 Python、PyTorch、CUDA、cuDNN、Transformers、CPU、系统版本、GPU 名称、CUDA capability、显存、`nvidia-smi` 和 `nvcc --version` 信息。

输出文件：

```text
results/environment.txt
results/nvidia_smi.txt
```

### 2. 基础异构计算实验

基础实验用于满足评分标准中对 CPU/GPU 对比、精度对比和单卡训练的要求。

| 脚本 | 内容 | 输出 |
|---|---|---|
| `src/bench_matmul.py` | CPU FP32、GPU FP32、GPU FP16、GPU BF16 矩阵乘法 benchmark | `results/matmul_benchmark.csv` |
| `src/precision_compare.py` | GPU FP32 与 GPU FP16 的速度、误差和显存对比 | `results/precision_compare.csv` |
| `src/train_mlp.py` | 合成分类数据上的 MLP 训练，包含 forward、backward、optimizer.step | `results/mlp_train_log.csv` |

### 3. 实际应用：Qwen 本地推理

`src/prepare_data.py` 从本地 HuggingFace 缓存中的公开数据集中抽取 prompt：

- `BelleGroup/train_0.5M_CN`
- `Salesforce/wikitext-2-raw-v1`

`src/bench_qwen_infer.py` 使用本地 `Qwen2.5-1.5B-Instruct` 模型，测试不同输入 token 上限和不同精度下的推理性能。

测试长度：

```text
128, 512, 1024, 2048, 4096
```

测试精度：

```text
FP32, FP16, BF16
```

记录指标：

- TTFT：首 token 延迟
- TPOT：后续 token 平均延迟
- tokens/s：解码吞吐
- peak_memory_mb：峰值显存
- actual_input_tokens：模型实际接收的输入 token 数
- generated_text_preview：生成文本预览
- status：运行状态或 OOM 错误信息

输出文件：

```text
data/prompts.jsonl
results/qwen_infer_benchmark.csv
```

### 4. CUDA 底层算子补充实验

底层算子实验用于体现软硬协同优化思想，而不是只停留在应用层。

| 脚本 | 内容 | 输出 |
|---|---|---|
| `src/bench_rmsnorm.py` | 对比 PyTorch RMSNorm 与 Fused RMSNorm CUDA 实现 | `results/rmsnorm_benchmark.csv` |
| `src/bench_int8_linear.py` | INT8 weight-only Linear 显存压缩与性能局限分析 | `results/int8_linear_benchmark.csv` |

说明：当前 INT8 Linear 主要展示权重显存压缩和量化误差，并不强行声称 naive INT8 实现一定能加速。真正稳定的 INT8 推理加速通常需要 cuBLASLt、CUTLASS 或 TensorRT 等更完整的底层 kernel 支持。

### 5. 可视化与报告

`src/make_plots.py` 会根据 CSV 结果生成图表：

```text
results/plots/matmul_cpu_gpu_speedup.png
results/plots/precision_fp32_fp16.png
results/plots/mlp_training_curve.png
results/plots/qwen_tokens_per_s.png
results/plots/qwen_memory_usage.png
results/plots/rmsnorm_speedup.png
results/plots/int8_linear_memory.png
results/plots/experiment_visual_summary.png
```

`src/make_report.py` 会生成 Markdown 报告：

```text
report/experiment_report.md
```

`src/make_report_docx.py` 可生成 Word 报告：

```text
report/experiment_report_final.docx
```

## 环境要求

推荐环境：

```text
Windows 11
NVIDIA GeForce RTX 4060 Ti 16GB
CUDA Toolkit 12.x
Visual Studio 2022 Build Tools
Python 3.10+
PyTorch with CUDA
Transformers
```

推荐 Python：

```powershell
C:\Users\xyz\.conda\envs\astra_internvl\python.exe
```

默认本地模型路径在 `src/common.py` 中配置：

```powershell
C:\Users\xyz\.cache\huggingface\hub\models--Qwen--Qwen2.5-1.5B-Instruct\snapshots\989aa7980e4cf806f80c7fef2b1adb7bc71aa306
```

如果模型路径不同，请修改 `src/common.py` 中的 `get_default_model_path()`，或运行 `src/bench_qwen_infer.py` 时使用 `--model-path` 指定。

## 安装依赖

```powershell
cd "C:\Users\xyz\Documents\New project\llm_cuda_optimization"
C:\Users\xyz\.conda\envs\astra_internvl\python.exe -m pip install -r requirements.txt
```

## 快速运行

快速版本用于验证代码能否跑通，矩阵规模、训练 epoch 和 Qwen 样本数较少。

```powershell
cd "C:\Users\xyz\Documents\New project\llm_cuda_optimization"
$env:PYTHON="C:\Users\xyz\.conda\envs\astra_internvl\python.exe"
powershell -ExecutionPolicy Bypass -File .\scripts\run_scoring_quick.ps1
```

## 完整运行

完整版本会依次运行环境检查、基础实验、公开数据集准备、Qwen 推理、RMSNorm、INT8 Linear、画图和 Markdown 报告生成。

```powershell
cd "C:\Users\xyz\Documents\New project\llm_cuda_optimization"
$env:PYTHON="C:\Users\xyz\.conda\envs\astra_internvl\python.exe"
powershell -ExecutionPolicy Bypass -File .\scripts\run_scoring_full.ps1
```

运行日志：

```text
results/run_scoring_quick.log
results/run_scoring_full.log
```

一键脚本采用“单步失败继续执行”的方式，某一步失败会写入日志，不会直接中断整个实验流程。基础实验的三个 CSV 是优先保证生成的文件：

```text
results/matmul_benchmark.csv
results/precision_compare.csv
results/mlp_train_log.csv
```

## 单独运行常用实验

环境检查：

```powershell
C:\Users\xyz\.conda\envs\astra_internvl\python.exe src\collect_env.py
```

矩阵乘法 benchmark：

```powershell
C:\Users\xyz\.conda\envs\astra_internvl\python.exe src\bench_matmul.py --sizes 512 1024 2048 4096 --warmup 5 --repeat 20
```

FP32/FP16 精度对比：

```powershell
C:\Users\xyz\.conda\envs\astra_internvl\python.exe src\precision_compare.py --sizes 512 1024 2048 4096 --warmup 5 --repeat 20
```

MLP 单卡训练：

```powershell
C:\Users\xyz\.conda\envs\astra_internvl\python.exe src\train_mlp.py --num-samples 50000 --epochs 5 --batch-size 512
```

公开数据集 prompt 准备：

```powershell
C:\Users\xyz\.conda\envs\astra_internvl\python.exe src\prepare_data.py --lengths 128 512 1024 2048 4096 --samples-per-length 3 --datasets belle wikitext
```

Qwen 推理 benchmark：

```powershell
C:\Users\xyz\.conda\envs\astra_internvl\python.exe src\bench_qwen_infer.py --lengths 128 512 1024 2048 4096 --dtypes fp32 fp16 bf16 --num-samples 3 --max-new-tokens 16
```

RMSNorm benchmark：

```powershell
C:\Users\xyz\.conda\envs\astra_internvl\python.exe src\bench_rmsnorm.py --prefer-standalone
```

INT8 Linear benchmark：

```powershell
C:\Users\xyz\.conda\envs\astra_internvl\python.exe src\bench_int8_linear.py
```

生成图表和报告：

```powershell
C:\Users\xyz\.conda\envs\astra_internvl\python.exe src\make_plots.py
C:\Users\xyz\.conda\envs\astra_internvl\python.exe src\make_report.py
```

## 本地生成文件

运行实验后，本地会生成以下文件：

```text
results/environment.txt
results/nvidia_smi.txt
results/matmul_benchmark.csv
results/precision_compare.csv
results/mlp_train_log.csv
results/qwen_infer_benchmark.csv
results/rmsnorm_benchmark.csv
results/int8_linear_benchmark.csv
results/plots/*.png
report/experiment_report.md
report/experiment_report_final.docx
```

## 实验逻辑

本项目的实验逻辑是：

1. 先通过环境检查确认 RTX 4060 Ti 16GB、CUDA、PyTorch 和 Transformers 软件栈可用。
2. 再用矩阵乘法、FP32/FP16 精度对比、MLP 训练建立基础异构计算性能认知。
3. 然后把基础实验中的精度、显存、吞吐规律迁移到 Qwen2.5-1.5B-Instruct 本地推理场景。
4. 最后通过 Fused RMSNorm 和 INT8 weight-only Linear 说明应用层性能问题可以进一步下沉到底层 CUDA 算子和数值表示层面分析。

因此，项目既包含课程评分标准中的基础实验，也包含大模型推理实际应用，并补充了自定义 CUDA 算子实验。

## 运行注意事项

- `input_length` 表示 tokenizer 后的输入 token 上限，不等于原始文本字符数。
- 4096 token 推理在 RTX 4060 Ti 16GB 上可能出现 OOM，这是长上下文推理显存压力的实验现象，报告中应如实说明。
- 如果 Windows 下 PyTorch CUDA Extension 编译不稳定，可优先使用 `src/bench_rmsnorm.py --prefer-standalone` 或 `cuda_ext/build_and_run_standalone_rmsnorm.bat`。
- 如果 CPU 训练耗时过长，可以在 MLP 实验中减少样本数或使用快速脚本，但报告中需要说明实验设置。
