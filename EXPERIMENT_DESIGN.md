# 实验方案设计

## 题目

基于 NVIDIA GeForce RTX 4060 Ti 16GB 的 Qwen2.5-1.5B-Instruct 推理优化：
混合精度、INT8 weight-only 量化与 CUDA RMSNorm 算子优化。

## 平台

硬件：

- GPU：NVIDIA GeForce RTX 4060 Ti 16GB
- 架构：Ada Lovelace，compute capability 8.9
- 显存：16GB

软件：

- OS：Windows 11
- CUDA Toolkit：12.6
- Python：`C:\Users\xyz\.conda\envs\astra_internvl\python.exe`
- PyTorch：2.11.0+cu126
- Transformers：5.8.0
- Nsight Compute：2024.3.2

当前缺失：

- `nsys`：Nsight Systems 命令行工具未找到。
- `cl.exe`：MSVC C++ 编译器未找到，Windows 上编译 PyTorch CUDA extension 需要它。

## 模型

模型使用本地缓存：

```text
Qwen2.5-1.5B-Instruct
```

路径：

```text
C:\Users\xyz\.cache\huggingface\hub\models--Qwen--Qwen2.5-1.5B-Instruct\snapshots\989aa7980e4cf806f80c7fef2b1adb7bc71aa306
```

模型结构参数：

- hidden size：1536
- layers：28
- attention heads：12
- model type：qwen2
- 高频底层算子：Linear/GEMM、RMSNorm、RoPE、Attention、KV Cache 读写

## 实验一：Baseline 与混合精度推理

目的：

验证不同精度下 Qwen2.5-1.5B 的端到端推理性能，并观察 Tensor Core 带来的收益。

配置：

- FP32
- FP16
- BF16
- attention implementation：SDPA
- batch size：1、2、4
- prompt length：短文本 45 token 左右，可进一步扩展到 512/1024 token
- output length：32/64 token

指标：

- prefill latency
- decode latency per token
- decode tokens/s
- peak GPU memory

运行命令：

```powershell
C:\Users\xyz\.conda\envs\astra_internvl\python.exe .\scripts\benchmark_inference.py --dtype fp16 --max-new-tokens 32 --repeat 3
```

建议补充命令：

```powershell
C:\Users\xyz\.conda\envs\astra_internvl\python.exe .\scripts\benchmark_inference.py --dtype bf16 --max-new-tokens 32 --repeat 3
C:\Users\xyz\.conda\envs\astra_internvl\python.exe .\scripts\benchmark_inference.py --dtype fp32 --max-new-tokens 16 --repeat 2
```

预期分析：

- FP16/BF16 权重占用约为 FP32 的一半。
- FP16/BF16 可使用 Tensor Core，prefill 阶段收益更明显。
- decode 阶段每步 token 较少，kernel launch 和访存开销占比更高。

## 实验二：INT8 Weight-only 量化

目的：

实现 Linear 权重的 per-channel INT8 weight-only 量化，验证显存压缩效果，并分析为什么朴素反量化不一定加速。

实现：

```text
scale_i = max(abs(W_i)) / 127
W_int8_i = round(W_i / scale_i)
Y = X_fp16 @ dequant(W_int8)
```

运行命令：

```powershell
C:\Users\xyz\.conda\envs\astra_internvl\python.exe .\scripts\weight_only_quant_demo.py
```

当前快速结果：

- 测试层：`model.layers.0.mlp.down_proj`
- FP16 权重存储：约 26.25 MB
- INT8 weight-only 存储：约 13.13 MB
- 压缩率：约 2.0x
- 平均误差：约 0.0204

报告重点：

量化减少了显存和权重带宽，但当前 PyTorch 演示版每次 forward 都执行反量化，所以不会加速。真正优化应使用 cuBLASLt 或 CUTLASS 实现 fused dequant + INT8 Tensor Core GEMM。

## 实验三：CUDA RMSNorm 底层算子优化

目的：

针对 Qwen2.5 中高频出现的 RMSNorm，实现自定义 CUDA kernel，展示底层算子优化能力。

公式：

```text
y = x / sqrt(mean(x^2) + eps) * weight
```

设计：

- 一个 CUDA block 处理一个 token 的 hidden vector。
- block 内线程并行计算平方和。
- shared memory 做 reduction。
- FP16 输入，FP32 累加，FP16 输出。
- hidden size 默认设置为 Qwen2.5-1.5B 的 1536。

运行命令：

```powershell
C:\Users\xyz\.conda\envs\astra_internvl\python.exe .\scripts\bench_rmsnorm.py --dtype fp16 --rows 512 --hidden 1536
```

当前状态：

代码已经实现，但本机缺少 MSVC `cl.exe`，因此 Windows 下暂时无法编译 PyTorch CUDA extension。安装 Visual Studio 2022 Build Tools 后可直接运行。

需要安装：

- Visual Studio 2022 Build Tools
- Desktop development with C++
- MSVC v143
- Windows 10/11 SDK

## Profiling 方案

可用：

```powershell
ncu --set full --target-processes all C:\Users\xyz\.conda\envs\astra_internvl\python.exe .\scripts\bench_rmsnorm.py --dtype fp16 --rows 512 --hidden 1536 --repeat 50
```

安装 Nsight Systems 后可用：

```powershell
nsys profile -o outputs\qwen_fp16 C:\Users\xyz\.conda\envs\astra_internvl\python.exe .\scripts\benchmark_inference.py --dtype fp16 --max-new-tokens 32 --repeat 2
```

观察指标：

- kernel duration
- achieved occupancy
- memory throughput
- SM utilization
- Tensor Core utilization
- kernel launch 间隔

## 最终报告结构

1. 实验背景：LLM 推理中的计算与访存瓶颈。
2. 硬件平台：RTX 4060 Ti 16GB 的 Tensor Core 和显存特点。
3. 软件栈：PyTorch、Transformers、CUDA extension、Nsight Compute。
4. Baseline：FP32/FP16/BF16 推理性能。
5. 瓶颈分析：prefill 与 decode 的差异。
6. 优化一：混合精度与 Tensor Core。
7. 优化二：INT8 weight-only 量化。
8. 优化三：CUDA RMSNorm 自定义算子。
9. 实验结果表格：latency、tokens/s、显存、误差、单算子耗时。
10. 总结：哪些优化有效、哪些需要更底层库支持。

