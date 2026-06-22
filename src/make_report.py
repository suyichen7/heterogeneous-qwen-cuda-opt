from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from common import REPORT_DIR, RESULTS_DIR, ensure_dirs, read_csv


TITLE = "基于 RTX 4060 Ti 16GB 的异构计算基础性能分析与 Qwen2.5-1.5B-Instruct 推理优化实验"


def md_table(rows: list[dict], columns: list[str], limit: int | None = None) -> str:
    if not rows:
        return "暂无数据。\n"
    rows = rows[:limit] if limit else rows
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(c, "")) for c in columns) + " |")
    return "\n".join(lines) + "\n"


def best_float(rows, key: str, default: float = 0.0) -> float:
    vals = []
    for r in rows:
        try:
            vals.append(float(r.get(key, "") or default))
        except ValueError:
            pass
    return max(vals) if vals else default


def main() -> None:
    ensure_dirs()
    env = (RESULTS_DIR / "environment.txt").read_text(encoding="utf-8") if (RESULTS_DIR / "environment.txt").exists() else "环境检查尚未生成。"
    matmul = read_csv(RESULTS_DIR / "matmul_benchmark.csv")
    precision = read_csv(RESULTS_DIR / "precision_compare.csv")
    mlp = read_csv(RESULTS_DIR / "mlp_train_log.csv")
    qwen = read_csv(RESULTS_DIR / "qwen_infer_benchmark.csv")
    rms = read_csv(RESULTS_DIR / "rmsnorm_benchmark.csv")
    int8 = read_csv(RESULTS_DIR / "int8_linear_benchmark.csv")

    ok_matmul = [r for r in matmul if r.get("status") == "ok"]
    ok_mlp = [r for r in mlp if r.get("status") == "ok"]
    ok_qwen = [r for r in qwen if r.get("status") == "ok"]
    ok_rms = [r for r in rms if r.get("status", "").startswith("ok")]
    ok_int8 = [r for r in int8 if r.get("status", "").startswith("ok")]

    max_matmul_speedup = best_float(ok_matmul, "speedup_vs_cpu_fp32")
    max_precision_speedup = best_float(precision, "speedup")
    max_qwen_tps = best_float(ok_qwen, "tokens_per_s")
    max_rms_speedup = best_float(ok_rms, "speedup_vs_two_kernel")
    int8_compression = best_float(ok_int8, "compression_ratio")

    lines: list[str] = []
    lines.append(f"# {TITLE}\n")
    lines.append("## 1 实验目的与要求\n")
    lines.append(
        "本实验根据《异构计算》实验报告成绩评定表进行重构，整体分为基础异构计算实验、实际应用实验和 CUDA 底层算子补充实验三部分。"
        "基础实验覆盖环境检查、CPU/GPU 矩阵乘法、FP32/FP16 精度与性能对比以及 MLP 单卡训练；实际应用部分保留 Qwen2.5-1.5B-Instruct 本地推理优化；底层补充实验保留 Fused RMSNorm 与 INT8 weight-only Linear。"
    )
    lines.append("\n## 2 实验环境与平台检查\n")
    lines.append("```text\n" + env.strip() + "\n```\n")
    lines.append("Windows/NVIDIA 平台下使用 nvidia-smi、nvcc --version 和 torch.cuda 信息替代 ROCm/rocminfo/HIP 检查。")

    lines.append("\n## 3 基础异构计算实验\n")
    lines.append("### 3.1 CPU/GPU 矩阵乘法 benchmark\n")
    lines.append("矩阵乘法是典型计算密集型任务，用于观察 CPU 与 GPU 在不同规模下的吞吐差异。GPU 计时使用 CUDA Event，CPU 计时使用 perf_counter。")
    lines.append(md_table(matmul, ["matrix_size", "device", "dtype", "mean_ms", "speedup_vs_cpu_fp32", "tflops", "status"], limit=16))
    lines.append(f"本轮实验中，GPU 相对 CPU FP32 的最高加速比为 **{max_matmul_speedup:.2f}x**。")
    lines.append("![matmul](../results/plots/matmul_cpu_gpu_speedup.png)\n")

    lines.append("### 3.2 FP32/FP16 精度与性能对比\n")
    lines.append("该实验使用同一组矩阵 A、B 计算 C=A@B，对比 GPU FP32 与 GPU FP16 的耗时、加速比和误差。")
    lines.append(md_table(precision, ["matrix_size", "fp32_ms", "fp16_ms", "speedup", "max_abs_error", "mean_abs_error", "relative_error"], limit=12))
    lines.append(f"FP16 相比 FP32 的最高加速比为 **{max_precision_speedup:.2f}x**。误差来源于半精度尾数位更少，适合吞吐优先且能容忍小误差的场景。")
    lines.append("![precision](../results/plots/precision_fp32_fp16.png)\n")

    lines.append("### 3.3 MLP 单卡训练实验\n")
    lines.append("MLP 训练使用合成分类数据，标签由固定随机线性分类器生成，避免依赖网络下载数据。训练流程包含 forward、backward 和 optimizer.step。")
    lines.append(md_table(mlp, ["mode", "epoch", "loss", "accuracy", "epoch_time_ms", "samples_per_s", "peak_memory_mb", "status"], limit=18))
    lines.append("![mlp](../results/plots/mlp_training_curve.png)\n")

    lines.append("### 3.4 实验记录与问题处理\n")
    lines.append(
        "所有基础实验均输出 CSV 文件：matmul_benchmark.csv、precision_compare.csv、mlp_train_log.csv。"
        "脚本在 CUDA 不可用、BF16 不支持或单项失败时写入 status 字段，避免整个流程中断。若 CPU 训练耗时过长，可使用 --skip-cpu 或减少样本数，并在报告中说明。"
    )

    lines.append("\n## 4 实际应用：Qwen2.5-1.5B-Instruct 本地推理\n")
    lines.append("### 4.1 应用场景与需求说明\n")
    lines.append("大语言模型推理是典型异构计算应用，主要瓶颈包括矩阵乘、KV cache 显存占用、逐 token decode 的小算子调度和访存开销。")
    lines.append("### 4.2 应用完整实现\n")
    lines.append("实验使用本地 Qwen2.5-1.5B-Instruct，读取 data/prompts.jsonl，并在不同输入长度下记录 TTFT、TPOT、tokens/s、显存和生成文本预览。")
    lines.append(md_table(qwen, ["input_length", "dtype", "sample_id", "actual_input_tokens", "ttft_ms", "tpot_ms", "tokens_per_s", "peak_memory_mb", "status"], limit=18))
    lines.append("![qwen tokens](../results/plots/qwen_tokens_per_s.png)\n")
    lines.append("![qwen memory](../results/plots/qwen_memory_usage.png)\n")
    lines.append("### 4.3 异构适配与基础实验关联\n")
    lines.append("Qwen 推理中的 Linear/MatMul 与基础矩阵乘实验相对应，FP16/BF16 推理与精度对比实验相对应，批处理和输入长度变化体现了实际应用中的资源占用变化。")
    lines.append("### 4.4 应用效果评价\n")
    lines.append(f"本轮 Qwen 推理实验中最高 decode 吞吐为 **{max_qwen_tps:.2f} tokens/s**。FP16/BF16 通常能降低显存并提高吞吐，但长输入会增加 KV cache 与 attention 相关开销。")

    lines.append("\n## 5 CUDA 底层算子补充实验\n")
    lines.append("### 5.1 Fused RMSNorm\n")
    lines.append("RMSNorm 是 Transformer 中高频出现的归一化算子。Fused 实现把归约、rsqrt、乘权重和写回合并，减少中间全局内存访问和 kernel launch。")
    lines.append(md_table(rms, ["implementation", "rows", "hidden", "mean_ms", "bandwidth_gb_s", "speedup_vs_two_kernel", "max_abs_error", "source", "status"]))
    lines.append(f"Fused RMSNorm 相对 two-kernel 的最高加速比为 **{max_rms_speedup:.2f}x**。")
    lines.append("![rmsnorm](../results/plots/rmsnorm_speedup.png)\n")

    lines.append("### 5.2 INT8 Weight-only Linear\n")
    lines.append("INT8 weight-only Linear 使用 INT8 权重和 FP16 激活，主要验证权重存储压缩和数值误差。当前 naive 实现包含显式反量化，不应描述为成功加速。")
    lines.append(md_table(int8, ["module", "fp16_storage_mb", "int8_storage_mb", "compression_ratio", "fp16_linear_ms", "int8_dequant_linear_ms", "mean_abs_error", "status"]))
    lines.append(f"INT8 weight-only 的权重存储压缩率约为 **{int8_compression:.2f}x**。")
    lines.append("![int8](../results/plots/int8_linear_memory.png)\n")

    lines.append("\n## 6 优化效果综合分析\n")
    lines.append("### 6.1 CPU/GPU 性能对比分析\n")
    lines.append("矩阵乘结果体现了 GPU 在大规模并行计算上的优势。矩阵规模越大，GPU 更容易摊薄 kernel launch 开销并发挥 Tensor Core/并行 SM 的吞吐能力。")
    lines.append("### 6.2 FP32/FP16 优化效果分析\n")
    lines.append("FP16 能降低显存带宽压力并使用低精度硬件路径，但会带来数值误差。对于推理和可容忍误差的训练，FP16/AMP 是有效优化手段。")
    lines.append("### 6.3 实际应用优化效果分析\n")
    lines.append("Qwen 推理部分将基础实验中的矩阵乘、半精度和显存占用规律迁移到真实 LLM 应用中，体现异构计算对实际文本生成任务的价值。")
    lines.append("### 6.4 优化原因与局限说明\n")
    lines.append("性能收益来自并行计算、半精度、批处理和算子融合；局限包括 Qwen 测试样本较少、RMSNorm 尚未接入端到端模型、INT8 Linear 仍是 naive dequant demo。")

    lines.append("\n## 7 总结与展望\n")
    lines.append(
        "本项目已按评分表重构为基础异构计算实验、Qwen 实际应用和 CUDA 底层算子补充实验。"
        "后续可继续扩展真实公开数据集、端到端替换 fused RMSNorm、使用 cuBLASLt/CUTLASS 实现 fused dequant + INT8 GEMM，并补充 Nsight Compute 硬件计数器截图。"
    )

    out = REPORT_DIR / "experiment_report.md"
    out.write_text("\n\n".join(lines) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()

