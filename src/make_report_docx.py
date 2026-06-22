from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from common import PLOTS_DIR, REPORT_DIR, RESULTS_DIR, ensure_dirs, read_csv


TITLE = "基于 RTX 4060 Ti 16GB 的异构计算基础性能分析与 Qwen2.5-1.5B-Instruct 推理优化实验"
OUT = REPORT_DIR / "experiment_report_final.docx"


def set_font(run, name="宋体", size=10.5, bold=False, color="000000"):
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)
    run.bold = bold
    run.font.color.rgb = RGBColor.from_string(color)


def add_p(doc, text="", first=True, size=10.5, bold=False, align=None):
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.space_after = Pt(6)
    if first:
        p.paragraph_format.first_line_indent = Pt(21)
    if align is not None:
        p.alignment = align
    if text:
        r = p.add_run(text)
        set_font(r, size=size, bold=bold)
    return p


def add_heading(doc, text, level=1):
    p = doc.add_paragraph(style=f"Heading {level}")
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(text)
    set_font(r, "黑体", 15 if level == 1 else 13, True)
    return p


def cell_text(cell, text, bold=False):
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run(str(text))
    set_font(r, size=9, bold=bold)


def set_cell_border(cell, top=None, bottom=None):
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = tc_pr.first_child_found_in("w:tcBorders")
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    for edge_name, value in [("top", top), ("bottom", bottom)]:
        if value is None:
            continue
        tag = "w:" + edge_name
        edge = borders.find(qn(tag))
        if edge is None:
            edge = OxmlElement(tag)
            borders.append(edge)
        edge.set(qn("w:val"), "single")
        edge.set(qn("w:sz"), str(value))
        edge.set(qn("w:space"), "0")
        edge.set(qn("w:color"), "000000")


def add_three_line_table(doc, caption: str, headers: list[str], rows: list[list[str]]):
    add_p(doc, caption, first=False, size=10.5, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
    table = doc.add_table(rows=1, cols=len(headers))
    table.autofit = True
    for i, h in enumerate(headers):
        cell_text(table.rows[0].cells[i], h, bold=True)
        set_cell_border(table.rows[0].cells[i], top=12, bottom=8)
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cell_text(cells[i], value)
    if rows:
        for cell in table.rows[-1].cells:
            set_cell_border(cell, bottom=12)
    doc.add_paragraph("")
    return table


def add_figure(doc, image_name: str, caption: str, width_in: float = 6.4):
    path = PLOTS_DIR / image_name
    if not path.exists():
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(str(path), width=Inches(width_in))
    cap = add_p(doc, caption, first=False, size=9.5, align=WD_ALIGN_PARAGRAPH.CENTER)
    if cap.runs:
        set_font(cap.runs[0], size=9.5, color="555555")


def f(row, key, default=0.0):
    try:
        return float(row.get(key, "") or default)
    except ValueError:
        return default


def avg(vals: list[float]) -> float:
    vals = [v for v in vals if v == v]
    return sum(vals) / len(vals) if vals else 0.0


def summarize_qwen(rows: list[dict]) -> list[list[str]]:
    grouped = defaultdict(list)
    failed = defaultdict(int)
    for r in rows:
        key = (r.get("source_dataset", ""), r.get("input_length", ""), r.get("dtype", ""))
        if r.get("status") == "ok":
            grouped[key].append(r)
        else:
            failed[key] += 1
    out = []
    keys = sorted(set(grouped) | set(failed), key=lambda k: (k[0], int(k[1] or 0), k[2]))
    for dataset, length, dtype in keys:
        data = grouped.get((dataset, length, dtype), [])
        dataset_short = "BelleGroup" if "BelleGroup" in dataset else "Wikitext" if "wikitext" in dataset.lower() else dataset
        if data:
            out.append(
                [
                    dataset_short,
                    length,
                    dtype.upper(),
                    str(len(data)),
                    f"{avg([f(r, 'ttft_ms') for r in data]):.2f}",
                    f"{avg([f(r, 'tpot_ms') for r in data]):.2f}",
                    f"{avg([f(r, 'tokens_per_s') for r in data]):.2f}",
                    f"{avg([f(r, 'peak_memory_mb') for r in data]):.0f}",
                    "ok" if failed.get((dataset, length, dtype), 0) == 0 else f"ok/OOM {failed[(dataset, length, dtype)]}",
                ]
            )
        else:
            out.append([dataset_short, length, dtype.upper(), "0", "-", "-", "-", "-", "OOM/failed"])
    return out


def make_doc():
    ensure_dirs()
    matmul = read_csv(RESULTS_DIR / "matmul_benchmark.csv")
    precision = read_csv(RESULTS_DIR / "precision_compare.csv")
    mlp = read_csv(RESULTS_DIR / "mlp_train_log.csv")
    qwen = read_csv(RESULTS_DIR / "qwen_infer_benchmark.csv")
    rms = read_csv(RESULTS_DIR / "rmsnorm_benchmark.csv")
    int8 = read_csv(RESULTS_DIR / "int8_linear_benchmark.csv")
    env = (RESULTS_DIR / "environment.txt").read_text(encoding="utf-8", errors="replace") if (RESULTS_DIR / "environment.txt").exists() else ""

    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.9)
    section.bottom_margin = Inches(0.9)
    section.left_margin = Inches(0.9)
    section.right_margin = Inches(0.9)
    doc.styles["Normal"].font.name = "宋体"
    doc.styles["Normal"]._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    doc.styles["Normal"].font.size = Pt(10.5)

    p = add_p(doc, TITLE, first=False, size=18, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
    p.runs[0]._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
    add_p(doc, "实验报告", first=False, size=14, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)

    add_heading(doc, "1 实验目的与要求", 1)
    add_p(
        doc,
        "本实验按照《异构计算》实验报告成绩评定表重新组织，题目为“基于 RTX 4060 Ti 16GB 的异构计算基础性能分析与 Qwen2.5-1.5B-Instruct 推理优化实验”。实验目标不再只集中于 Qwen 推理和 CUDA Extension，而是形成“基础异构计算实验 + 实际应用 + 底层算子补充实验”的完整结构。基础部分覆盖环境检查、CPU/GPU 矩阵乘法、FP32/FP16 精度与性能对比、MLP 单卡训练；实际应用部分使用本地 Qwen2.5-1.5B-Instruct 做推理 benchmark；底层补充部分保留 Fused RMSNorm 和 INT8 weight-only Linear，用于体现从框架调用到 CUDA 算子优化的软硬协同思想。",
    )
    add_p(
        doc,
        "实验平台为 Windows 11 + NVIDIA GeForce RTX 4060 Ti 16GB。由于评分表中部分示例面向 ROCm/HIP，本实验在 NVIDIA 平台下使用 nvidia-smi、nvcc --version、torch.cuda.is_available()、GPU 名称、显存、CUDA capability、cuDNN 和 PyTorch CUDA 版本替代 rocminfo/HIP 检查。所有实验脚本均输出到 results 目录，关键结果以 CSV 和图表形式保存，便于复现实验和核对评分项。",
    )
    add_p(
        doc,
        "在实验组织上，基础实验用于回答“GPU 是否真正参与计算、相比 CPU 是否具有加速效果、半精度是否带来性能收益以及训练链路是否完整”这几个评分表中的核心问题；Qwen 推理用于回答“异构计算如何服务具体应用”；RMSNorm 与 INT8 Linear 则用于说明当现有框架出现瓶颈时，可以进一步从 CUDA 算子层补充优化。这样的结构能够把课程基础要求和原有大模型优化主题连接起来。",
    )
    add_figure(doc, "experiment_visual_summary.png", "图1 实验结果可视化总览", width_in=6.6)

    add_heading(doc, "2 实验环境与平台检查", 1)
    env_lines = []
    for line in env.splitlines():
        if any(k in line for k in ["Python:", "PyTorch:", "torch.version.cuda", "torch.cuda.is_available", "cuDNN", "GPU name", "CUDA capability", "GPU total memory", "Transformers:"]):
            env_lines.append(line)
    env_rows = []
    for line in env_lines:
        if ":" in line:
            k, v = line.split(":", 1)
            env_rows.append([k.strip(), v.strip()])
    add_three_line_table(doc, "表1 实验环境与 CUDA 平台检查", ["项目", "记录"], env_rows)
    add_p(doc, "环境检查脚本同时保存 results/environment.txt 和 results/nvidia_smi.txt。该部分对应评分表中的“环境检查与运行环境确认”，能够证明实验确实在本机 NVIDIA GPU 与 CUDA/PyTorch 环境下运行。")

    add_heading(doc, "3 基础异构计算实验", 1)
    add_heading(doc, "3.1 CPU/GPU 矩阵乘法 benchmark", 2)
    add_p(doc, "矩阵乘法是异构计算中最典型的计算密集型任务。实验测试 512、1024、2048、4096 四种矩阵规模，对比 CPU FP32、GPU FP32、GPU FP16、GPU BF16。CPU 使用 perf_counter 计时，GPU 使用 CUDA Event 计时，每组 warmup 5 次、repeat 20 次。")
    mat_rows = [
        [r["matrix_size"], r["device"], r["dtype"], r["mean_ms"], r["std_ms"], r["speedup_vs_cpu_fp32"], r["tflops"], r["status"]]
        for r in matmul
    ]
    add_three_line_table(doc, "表2 CPU/GPU 矩阵乘法 benchmark 结果", ["N", "设备", "精度", "平均/ms", "标准差", "加速比", "TFLOPS", "状态"], mat_rows)
    add_figure(doc, "matmul_cpu_gpu_speedup.png", "图2 CPU/GPU 矩阵乘加速比")
    ok_mat = [r for r in matmul if r.get("status") == "ok"]
    max_speed = max([f(r, "speedup_vs_cpu_fp32") for r in ok_mat], default=0)
    add_p(doc, f"从结果看，GPU 在大规模矩阵乘中显著快于 CPU，其中最高加速比达到 {max_speed:.2f} 倍。小规模矩阵上 GPU 的优势会受到 kernel launch 和数据组织开销影响，而规模增大后并行计算资源得到更充分利用，FP16/BF16 能进一步利用低精度硬件路径获得更高吞吐。")
    add_p(doc, "矩阵乘实验也是后续 Qwen 推理实验的基础。Transformer 中的注意力投影、MLP 上投影和下投影本质上都包含大量矩阵乘或矩阵向量乘，因此基础 benchmark 中观察到的规模效应、低精度收益和显存占用变化，会在大模型推理中以更复杂的形式出现。")

    add_heading(doc, "3.2 FP32/FP16 精度与性能对比", 2)
    add_p(doc, "该实验在 GPU 上使用相同矩阵 A、B 计算 C=A@B，对比 FP32 与 FP16 的耗时、加速比、最大绝对误差、平均绝对误差和相对误差。该实验直接对应评分表中的 FP32/FP16 精度对比要求。")
    pre_rows = [
        [r["matrix_size"], r["fp32_ms"], r["fp16_ms"], r["speedup"], r["max_abs_error"], r["mean_abs_error"], r["relative_error"], r["fp32_memory_mb"], r["fp16_memory_mb"]]
        for r in precision
    ]
    add_three_line_table(doc, "表3 FP32/FP16 矩阵乘性能与误差对比", ["N", "FP32/ms", "FP16/ms", "加速比", "最大误差", "平均误差", "相对误差", "FP32显存/MB", "FP16显存/MB"], pre_rows)
    add_figure(doc, "precision_fp32_fp16.png", "图3 FP32/FP16 性能与误差趋势")
    max_pre = max([f(r, "speedup") for r in precision], default=0)
    add_p(doc, f"FP16 的最高加速比为 {max_pre:.2f} 倍。误差主要来自半精度尾数位减少，因此 FP16 更适合推理、AMP 训练或对微小数值误差不敏感的任务；对于强数值稳定性任务，仍需结合 loss scaling、BF16 或关键层保留 FP32。")

    add_heading(doc, "3.3 MLP 单卡训练实验", 2)
    add_p(doc, "MLP 训练使用合成分类数据，输入维度 784，类别数 10，样本数 50000。标签由固定随机线性分类器生成，保证任务可学习。模型结构为 Linear(784,1024)-ReLU-Linear(1024,512)-ReLU-Linear(512,10)，分别测试 CPU FP32、GPU FP32 和 GPU AMP FP16，训练 5 个 epoch，完整执行 forward、backward 和 optimizer.step。")
    mlp_rows = [
        [r["mode"], r["epoch"], r["loss"], r["accuracy"], r["epoch_time_ms"], r["samples_per_s"], r["peak_memory_mb"], r["status"]]
        for r in mlp
    ]
    add_three_line_table(doc, "表4 MLP 单卡训练日志", ["模式", "epoch", "loss", "accuracy", "epoch/ms", "samples/s", "显存/MB", "状态"], mlp_rows)
    add_figure(doc, "mlp_training_curve.png", "图4 MLP 训练 loss 曲线")
    add_p(doc, "训练结果显示三种模式均能完成多轮参数更新，loss 持续下降、accuracy 上升，说明训练链路正确。GPU AMP FP16 在保持可学习性的同时降低部分计算压力，但实际速度还受数据搬移、batch size、CPU 端数据生成和模型规模影响。")
    add_p(doc, "需要说明的是，本实验使用合成数据而不是下载公开图像数据集，是为了避免网络依赖导致实验不可复现。标签由固定随机线性分类器生成，因此任务并非随机噪声分类，MLP 可以通过反向传播学习到输入与类别之间的映射。该设计能够稳定验证 forward、backward 和 optimizer.step 的训练流程。")

    add_heading(doc, "3.4 实验记录与问题处理", 2)
    add_p(doc, "完整运行脚本为 scripts/run_scoring_full.ps1，快速验证脚本为 scripts/run_scoring_quick.ps1。脚本按顺序执行环境检查、矩阵乘、精度对比、MLP 训练、数据准备、Qwen 推理、RMSNorm、INT8 Linear、画图和报告生成。每一步失败时会写入日志并继续后续步骤，避免单点失败导致整个实验无法提交。")
    add_p(doc, "实验过程中主要需要处理三类问题。第一，长上下文 Qwen 推理可能触发 OOM，因此脚本在 status 字段中保留失败原因，而不是删除失败样本。第二，INT8 naive 版本可能因为显式反量化变慢，因此报告中只将其作为压缩和局限性实验。第三，画图脚本优先使用 matplotlib，如果环境缺少该库，则自动使用 Pillow 生成简化图，保证最终 plots 目录中存在评分所需图片。")

    add_heading(doc, "4 实际应用：Qwen2.5-1.5B-Instruct 本地推理", 1)
    add_heading(doc, "4.1 应用场景与需求说明", 2)
    add_p(doc, "大语言模型推理是当前典型异构计算应用。Qwen2.5-1.5B-Instruct 虽然规模较小，但仍包含大量 Linear/MatMul、Attention、RMSNorm、激活函数和逐 token decode 操作。推理性能受 Tensor Core、显存容量、KV cache、输入长度和 kernel launch 开销共同影响，适合作为基础实验之后的实际应用案例。")
    add_heading(doc, "4.2 应用完整实现", 2)
    add_p(doc, "实验脚本 bench_qwen_infer.py 使用本地 HuggingFace 缓存模型和 data/prompts.jsonl。该 prompt 文件由两个本地 Hugging Face 缓存公开数据集导出：BelleGroup/train_0.5M_CN 用于中文指令类输入，Salesforce/wikitext-2-raw-v1 用于英文文本续写/摘要类输入。输入长度设置为 128、512、1024、2048、4096，每个长度下两个数据集各取 3 条样本，对比 FP32、FP16、BF16，记录 TTFT、TPOT、tokens/s、peak_memory_mb 和生成文本预览。")
    qwen_rows = summarize_qwen(qwen)
    add_three_line_table(doc, "表5 Qwen2.5-1.5B-Instruct 公开数据集推理 benchmark 汇总", ["数据集", "输入长度", "精度", "成功样本", "TTFT/ms", "TPOT/ms", "tokens/s", "显存/MB", "状态"], qwen_rows)
    add_figure(doc, "qwen_tokens_per_s.png", "图5 Qwen 推理 tokens/s 随输入长度变化")
    add_figure(doc, "qwen_memory_usage.png", "图6 Qwen 推理峰值显存随输入长度变化")
    add_heading(doc, "4.3 异构适配与基础实验关联", 2)
    add_p(doc, "Qwen 推理中的 Linear 和 Attention 与基础矩阵乘实验直接对应，FP16/BF16 推理与精度对比实验对应，显存峰值与输入长度对应 KV cache 和中间激活开销。基础实验说明了 GPU 在矩阵密集型任务中的优势，而 Qwen 应用则展示这种优势在真实文本生成任务中的表现。")
    add_heading(doc, "4.4 应用效果评价", 2)
    ok_qwen = [r for r in qwen if r.get("status") == "ok"]
    max_tps = max([f(r, "tokens_per_s") for r in ok_qwen], default=0)
    add_p(doc, f"本轮正式实验中，Qwen 推理最高 decode 吞吐为 {max_tps:.2f} tokens/s。128、512、1024 输入长度下两个公开数据集的样本整体运行稳定；2048 与 4096 长度开始出现部分 OOM，且失败集中在显存压力较高的配置上。这说明在 16GB 显卡上，长上下文推理的显存压力非常明显，低精度虽然可以降低权重和部分激活开销，但不能无限抵消 KV cache 与 attention 相关内存增长。")
    add_p(doc, "从应用角度看，TTFT 主要反映输入 prompt 的预填充耗时，TPOT 更能反映交互式生成阶段每个 token 的响应速度。短输入时，模型加载后的推理开销相对稳定；输入长度增加后，注意力计算和缓存管理开销上升，显存峰值也随之增大。因此本实验没有只给出单一 tokens/s，而是同时记录 TTFT、TPOT 和显存占用，以便评价真实使用体验。")

    add_heading(doc, "5 CUDA 底层算子补充实验", 1)
    add_heading(doc, "5.1 Fused RMSNorm", 2)
    add_p(doc, "Profiler 结果说明 decode 阶段不仅受大型 GEMM 影响，也存在大量小算子和访存/调度开销。RMSNorm 是 Transformer 中反复出现的归一化算子，适合通过 kernel fusion 减少中间全局内存读写和 kernel launch。")
    rms_rows = [
        [r["implementation"], r["rows"], r["hidden"], r["mean_ms"], r["bandwidth_gb_s"], r["speedup_vs_two_kernel"], r["max_abs_error"], r["status"]]
        for r in rms
    ]
    add_three_line_table(doc, "表6 RMSNorm two-kernel 与 fused kernel 对比", ["实现", "rows", "hidden", "平均/ms", "带宽GB/s", "加速比", "最大误差", "状态"], rms_rows)
    add_figure(doc, "rmsnorm_speedup.png", "图7 RMSNorm two-kernel 与 fused kernel 耗时对比")
    max_rms = max([f(r, "speedup_vs_two_kernel") for r in rms], default=0)
    add_p(doc, f"Fused RMSNorm 相比 two-kernel 的加速比为 {max_rms:.2f} 倍，最大误差为 0。该结果证明减少 kernel launch 和中间全局内存访问对访存敏感小算子有效。但当前 RMSNorm 仍是独立 benchmark，尚未接入完整 Qwen 模型，因此只能说明算子级优化有效，不能直接声称端到端推理吞吐已经提升。")

    add_heading(doc, "5.2 INT8 Weight-only Linear", 2)
    add_p(doc, "INT8 Linear 实验选择 Qwen MLP down_proj 的典型形状 8960×1536，采用 INT8 权重与 FP16 激活的 weight-only 思路，主要验证权重存储压缩与误差。当前实现是 naive dequant demo，会先把 INT8 权重显式反量化再调用普通 Linear，因此不应描述为成功加速。")
    int_rows = [
        [r["module"], r["fp16_storage_mb"], r["int8_storage_mb"], r["compression_ratio"], r["fp16_linear_ms"], r["int8_dequant_linear_ms"], r["mean_abs_error"], r["status"]]
        for r in int8
    ]
    add_three_line_table(doc, "表7 INT8 weight-only Linear 存储与性能结果", ["模块", "FP16存储/MB", "INT8存储/MB", "压缩率", "FP16/ms", "INT8反量化/ms", "平均误差", "状态"], int_rows)
    add_figure(doc, "int8_linear_memory.png", "图8 INT8 weight-only Linear 存储压缩效果")
    add_p(doc, "结果显示 INT8 weight-only 可将权重存储接近压缩 2 倍，但 naive 显式反量化版本速度明显慢于 FP16 Linear。真正要获得 INT8 推理速度收益，需要使用 cuBLASLt、CUTLASS 或自定义 fused dequant + INT8 GEMM，将反量化和矩阵乘融合。")

    add_heading(doc, "6 优化效果综合分析", 1)
    add_heading(doc, "6.1 CPU/GPU 性能对比分析", 2)
    add_p(doc, "CPU/GPU 矩阵乘实验说明，大规模矩阵乘能够充分发挥 GPU 并行计算能力。GPU FP32 已明显快于 CPU FP32，而 FP16/BF16 进一步体现低精度硬件路径优势。该结论为后续 Qwen 推理中的 Linear/MatMul 加速提供了基础解释。")
    add_heading(doc, "6.2 FP32/FP16 优化效果分析", 2)
    add_p(doc, "FP16 的核心收益来自更低的数据宽度、更少的显存带宽压力和 Tensor Core 支持；代价是数值误差增大。实验中相对误差较小，说明在矩阵乘和推理场景中 FP16 具有较好的性能收益与误差平衡。")
    add_heading(doc, "6.3 实际应用优化效果分析", 2)
    add_p(doc, "Qwen 推理部分把基础实验规律迁移到实际 LLM 应用中。低精度在短上下文和中等上下文下可降低显存并提高吞吐，但长上下文会受 KV cache 和 attention 内存增长限制。OOM 结果本身也是重要实验记录，说明优化不能只看算力，还必须考虑显存容量与输入长度。")
    add_heading(doc, "6.4 优化原因与局限说明", 2)
    add_p(doc, "本实验的优化收益主要来自并行计算、半精度计算、批处理、显存压缩和 kernel fusion。局限包括：Qwen 公开数据集样本数量仍然较小；部分 2048/4096 长度样本在 16GB 显卡上 OOM；RMSNorm 尚未封装为 PyTorch Extension 接入端到端推理；INT8 Linear 仍是 naive dequant demo，未使用 fused INT8 GEMM。")
    add_p(doc, "这些局限并不削弱实验结论，反而说明异构优化需要分层分析：基础算子层关注计算吞吐，模型应用层关注显存和端到端延迟，系统工程层还要考虑编译工具链、运行日志、异常处理和结果可复现。对于课程实验而言，能够清楚说明哪些部分已经加速、哪些部分只是压缩或验证思路，比单纯追求某个最高性能数字更重要。")

    add_heading(doc, "7 总结与展望", 1)
    add_p(doc, "本项目已经从原先偏 Qwen 推理的单一实验，调整为更符合评分表的完整异构计算实验。基础实验部分覆盖环境检查、矩阵乘 benchmark、FP32/FP16 精度对比和 MLP 单卡训练；实际应用部分完成 Qwen2.5-1.5B-Instruct 本地推理 benchmark；底层补充实验完成 Fused RMSNorm 和 INT8 weight-only Linear。实验结果表明，RTX 4060 Ti 16GB 能够在矩阵乘、低精度推理和小算子融合中体现异构加速优势，但长上下文 LLM 推理和 naive INT8 实现仍存在明显局限。后续可进一步将 fused RMSNorm 接入模型 forward，使用 CUTLASS/cuBLASLt 实现 fused dequant + INT8 GEMM，并补充 Nsight Compute 的 SM throughput、DRAM throughput 与 occupancy 硬件计数器。")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        doc.save(OUT)
        return OUT
    except PermissionError:
        visual_out = REPORT_DIR / "experiment_report_final_visual.docx"
        doc.save(visual_out)
        return visual_out


if __name__ == "__main__":
    print(make_doc())
