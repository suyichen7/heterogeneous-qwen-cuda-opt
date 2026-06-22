# 基于 RTX 4060 Ti 16GB 的异构计算基础性能分析与 Qwen2.5-1.5B-Instruct 推理优化实验

本项目是《异构计算》课程实验代码，结构为“基础异构计算实验 + Qwen 本地推理应用 + CUDA 底层算子补充实验”。代码可在 Windows + NVIDIA CUDA + PyTorch 环境下运行，并自动生成实验结果和可视化图表。

## 项目结构

```text
llm_cuda_optimization/
+-- cuda_ext/                  # RMSNorm CUDA/C++ 实现
+-- data/                      # prepare_data.py 生成的构造 prompt 文件
+-- results/                   # 本地生成的 CSV、环境信息和图表
|   +-- plots/
+-- scripts/
|   +-- run_scoring_quick.ps1
|   +-- run_scoring_full.ps1
+-- src/                       # 实验主代码
+-- requirements.txt
+-- README.md
```

## 实验内容

1. 环境检查：记录 Python、PyTorch、CUDA、cuDNN、Transformers、CPU、GPU、显存、`nvidia-smi` 和 `nvcc` 信息。
2. 基础异构计算实验：CPU/GPU 矩阵乘法 benchmark、FP32/FP16 精度与性能对比、MLP 单卡训练。
3. Qwen 推理应用：使用构造 instruction benchmark prompt 测试本地 Qwen2.5-1.5B-Instruct 的 FP32、FP16、BF16 推理表现。
4. CUDA 底层算子补充：Fused RMSNorm benchmark 与 INT8 weight-only Linear benchmark。
5. 可视化：根据 CSV 结果生成 PNG 图表。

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

Qwen 模型权重不随仓库提供，需要提前下载到本地。运行前建议设置模型路径：

```powershell
$env:QWEN_MODEL_PATH="D:\models\Qwen2.5-1.5B-Instruct"
```

也可以在运行 `src\bench_qwen_infer.py` 时使用 `--model-path` 指定。

## 安装依赖

```powershell
cd llm_cuda_optimization
python -m pip install -r requirements.txt
```

## 快速运行

快速版本用于验证流程能否跑通，矩阵规模、训练 epoch 和 Qwen 样本数较少。

```powershell
cd llm_cuda_optimization
$env:PYTHON="python"
$env:QWEN_MODEL_PATH="D:\models\Qwen2.5-1.5B-Instruct"
powershell -ExecutionPolicy Bypass -File .\scripts\run_scoring_quick.ps1
```

## 完整运行

完整版本会依次运行环境检查、基础实验、构造数据集准备、Qwen 推理、RMSNorm、INT8 Linear 和画图。

```powershell
cd llm_cuda_optimization
$env:PYTHON="python"
$env:QWEN_MODEL_PATH="D:\models\Qwen2.5-1.5B-Instruct"
powershell -ExecutionPolicy Bypass -File .\scripts\run_scoring_full.ps1
```

一键脚本采用“单步失败继续执行”的方式，失败信息会写入日志：

```text
results/run_scoring_quick.log
results/run_scoring_full.log
```

## 单独运行

环境检查：

```powershell
python src\collect_env.py
```

矩阵乘法 benchmark：

```powershell
python src\bench_matmul.py --sizes 512 1024 2048 4096 --warmup 5 --repeat 20
```

FP32/FP16 精度对比：

```powershell
python src\precision_compare.py --sizes 512 1024 2048 4096 --warmup 5 --repeat 20
```

MLP 单卡训练：

```powershell
python src\train_mlp.py --num-samples 50000 --epochs 5 --batch-size 512
```

构造 instruction benchmark prompt：

```powershell
python src\prepare_data.py --lengths 128 512 1024 2048 4096 --samples-per-length 3
```

Qwen 推理 benchmark：

```powershell
python src\bench_qwen_infer.py --lengths 128 512 1024 2048 4096 --dtypes fp32 fp16 bf16 --num-samples 3 --max-new-tokens 16
```

RMSNorm benchmark：

```powershell
python src\bench_rmsnorm.py --prefer-standalone
```

INT8 Linear benchmark：

```powershell
python src\bench_int8_linear.py
```

生成图表：

```powershell
python src\make_plots.py
```

## 生成文件

运行后会生成：

```text
data/prompts.jsonl
results/environment.txt
results/nvidia_smi.txt
results/matmul_benchmark.csv
results/precision_compare.csv
results/mlp_train_log.csv
results/qwen_infer_benchmark.csv
results/rmsnorm_benchmark.csv
results/int8_linear_benchmark.csv
results/plots/*.png
```

## 复现说明

`data/prompts.jsonl` 由 `src\prepare_data.py` 自动生成，因此仓库不需要包含数据文件。Qwen 模型权重需要用户自行准备，并通过 `QWEN_MODEL_PATH` 或 `--model-path` 指定。基础实验、MLP 训练、RMSNorm 和 INT8 Linear benchmark 不依赖外部数据集。

`input_length` 表示 tokenizer 后的输入 token 上限，不等于原始文本字符数。4096 token 推理在 16GB 显存上可能出现 OOM，这是长上下文推理显存压力的实验现象。
