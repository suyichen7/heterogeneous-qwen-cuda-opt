# 当前实验结果汇总

实验平台：

- GPU：NVIDIA GeForce RTX 4060 Ti 16GB
- CUDA：12.6
- 模型：Qwen2.5-1.5B-Instruct
- 模型 hidden size：1536
- 运行环境：`C:\Users\xyz\.conda\envs\astra_internvl\python.exe`

## 1. Qwen2.5 推理性能

当前主实验已改为使用项目内公开风格指令测试集：

```text
data/prompts_open.jsonl
```

该测试集包含 16 条 instruction benchmark 风格 prompt，覆盖 CUDA、LLM 推理、问答、数学和摘要任务。它用于推理性能测试，不作为训练集。

配置：

- batch size：2
- samples：16
- output tokens：16
- attention implementation：SDPA

| 精度 | 平均 prefill latency | 平均 decode ms/token step | 平均 decode tokens/s | 峰值显存 |
|---|---:|---:|---:|---:|
| FP32 | 39.47 ms | 33.73 ms | 59.29 tokens/s | 5.8256 GB |
| BF16 | 24.79 ms | 25.60 ms | 78.15 tokens/s | 2.9172 GB |
| FP16 | 23.82 ms | 23.54 ms | 84.97 tokens/s | 2.9172 GB |

结论：

- Qwen2.5-1.5B 可以在 RTX 4060 Ti 16GB 上稳定进行本地推理。
- FP16/BF16 显存占用接近，均约 2.92GB，约为 FP32 的一半。
- 在该 16 条公开风格 prompt 测试集上，FP16 decode 吞吐最高，约为 FP32 的 1.43x。
- BF16 也明显快于 FP32，decode 吞吐约为 FP32 的 1.32x。
- decode 阶段每步只生成一个 token，kernel launch 与访存开销占比更明显。

## 2. INT8 Weight-only 量化

测试层：

```text
model.layers.0.mlp.down_proj
```

层形状：

```text
1536 x 8960
```

正式配置：

- batch：8
- seq：128
- repeat：100

| 指标 | 结果 |
|---|---:|
| FP16 权重存储 | 26.25 MB |
| INT8 weight-only 存储 | 13.1279 MB |
| 压缩率 | 1.9996x |
| max abs error | 0.5088 |
| mean abs error | 0.0204 |
| FP16 Linear | 0.7433 ms |
| INT8 反量化 Linear 演示 | 1.1816 ms |

结论：

- INT8 weight-only 对该 Linear 层实现了接近 2 倍的权重存储压缩。
- 朴素 PyTorch 实现需要先把 INT8 权重反量化回 FP16 再做矩阵乘，因此速度不如原生 FP16 Linear。
- 真正加速需要 fused dequant + GEMM，或使用 cuBLASLt/CUTLASS 的 INT8 Tensor Core kernel。

## 3. 独立 CUDA RMSNorm 融合算子

配置：

- rows：512
- hidden：1536
- repeat：200
- dtype：FP16 输入，FP32 累加，FP16 输出

| 实现 | 平均耗时 | 近似带宽 |
|---|---:|---:|
| Two-kernel RMSNorm | 0.014172 ms | 333.45 GB/s |
| Fused RMSNorm | 0.008361 ms | 376.61 GB/s |

| 指标 | 结果 |
|---|---:|
| 加速比 | 1.695x |
| max abs error | 0.00000000 |

结论：

- 融合 RMSNorm 把 reduction 与 scale/apply 合并到一个 CUDA kernel 中。
- 相比两阶段实现，减少了一次 kernel launch，并减少了中间 `inv_rms` 的全局内存读写。
- 在 Qwen2.5-1.5B 的 hidden size 1536 上，fused RMSNorm 得到约 1.7 倍单算子加速。

## 可写入报告的总述

本实验采用 PyTorch + Transformers 完成 Qwen2.5-1.5B-Instruct 的端到端推理测试，使用 FP16/BF16 混合精度降低显存占用并利用 Ada 架构 Tensor Core；随后对模型中的 MLP Linear 层实现 INT8 weight-only 量化，验证权重存储压缩效果；最后针对 Qwen 高频算子 RMSNorm 编写独立 CUDA C++ kernel，通过算子融合减少 kernel launch 和全局内存访问，在 RTX 4060 Ti 上取得约 1.7x 单算子加速。实验体现了从框架级推理、数值精度压缩到底层 CUDA kernel 优化的软硬协同设计思想。

## 4. 性能瓶颈定位实验

补充脚本：

```text
scripts/profile_inference_bottleneck.py
```

运行配置：

- dtype：BF16
- input tokens：45
- decode tokens：8
- attention implementation：SDPA

阶段计时结果：

| 指标 | 结果 |
|---|---:|
| prefill latency | 30.07 ms |
| decode total latency | 198.62 ms |
| decode average step latency | 24.83 ms |
| decode throughput | 40.28 tokens/s |
| peak memory | 2.8998 GB |

PyTorch Profiler 热点显示：

| 热点 | 现象 |
|---|---|
| `aten::linear` | CUDA total 约 108.73 ms，1773 次调用 |
| `aten::matmul` | CUDA total 约 101.41 ms，1530 次调用 |
| `aten::mm` | self CUDA 约 100.32 ms，1017 次调用 |
| BF16 GEMV kernels | CUDA self time 占比最高，单 token decode 阶段大量出现 |
| `aten::mul/to/copy_/cat/add` | 小算子调用次数多，体现 decode 阶段调度与访存开销 |

瓶颈定位结论：

- Qwen2.5 decode 阶段每次只生成一个 token，计算粒度小。
- 热点主要集中在 Linear/GEMM/GEMV，同时伴随大量小算子和数据搬运操作。
- 对 decode 阶段高频小算子做融合，可以减少 kernel launch 和中间全局内存访问。
- 因此本实验选择 Qwen 中每层都会出现的 RMSNorm 作为底层 CUDA 优化目标。

对应优化方案：

```text
Two-kernel RMSNorm:
  reduce kernel -> 写 inv_rms -> apply kernel -> 输出

Fused RMSNorm:
  一个 kernel 内完成平方和归约、rsqrt、乘 weight、写输出
```

该优化已经在独立 CUDA C++ benchmark 中实现，并取得约 1.7x 单算子加速。

## 5. Nsight Compute 调优实验

本机已安装 Nsight Compute：

```text
C:\Program Files\NVIDIA Corporation\Nsight Compute 2024.3.2
```

已补充运行脚本：

```text
cuda_ext/run_ncu_rmsnorm.bat
```

推荐在普通本机终端中运行：

```cmd
cd /d "C:\Users\xyz\Documents\New project\llm_cuda_optimization\cuda_ext"
run_ncu_rmsnorm.bat
```

目标分析对象：

```text
outputs\standalone\standalone_rmsnorm.exe
```

关注指标：

- kernel duration
- SM throughput
- DRAM throughput
- achieved occupancy
- global memory load/store

当前 Codex 会话中直接调用 `ncu` 时，Nsight Compute 返回：

```text
==ERROR== Launching the target application failed.
```

因此本轮自动化运行未能生成 `.ncu-rep`。不过 CUDA Event 计时与程序内近似带宽估算已完成，可作为基础 kernel 调优证据；如果在本机独立终端运行 `run_ncu_rmsnorm.bat` 成功，报告中可以进一步补充 Nsight Compute 的 SM/DRAM/occupancy 截图。
