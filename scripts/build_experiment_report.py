from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "heterogeneous_qwen_cuda_report.docx"


def font_run(run, name="宋体", size=10.5, bold=False, color=None):
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)
    run.bold = bold
    if color:
        run.font.color.rgb = RGBColor.from_string(color)


def shade(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def borders(table):
    tbl_pr = table._tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for edge in ["top", "left", "bottom", "right", "insideH", "insideV"]:
        e = OxmlElement("w:" + edge)
        e.set(qn("w:val"), "single")
        e.set(qn("w:sz"), "6")
        e.set(qn("w:space"), "0")
        e.set(qn("w:color"), "A6A6A6")
        b.append(e)
    tbl_pr.append(b)


def cell_text(cell, text, bold=False, fill=None):
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if len(str(text)) < 18 else WD_ALIGN_PARAGRAPH.LEFT
    r = p.add_run(str(text))
    font_run(r, size=9.5, bold=bold, color="FFFFFF" if fill and fill != "D9EAF7" else None)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    if fill:
        shade(cell, fill)


def add_table(doc, headers, rows):
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    for i, h in enumerate(headers):
        cell_text(table.rows[0].cells[i], h, True, "1F4E79")
    for row in rows:
        cells = table.add_row().cells
        for i, v in enumerate(row):
            cell_text(cells[i], v)
    borders(table)
    doc.add_paragraph("")
    return table


def heading(doc, text, level=1):
    p = doc.add_paragraph(style=f"Heading {level}")
    r = p.add_run(text)
    font_run(r, "黑体", 15 if level == 1 else 13, True, "1F4E79")
    return p


def para(doc, text, first=True):
    p = doc.add_paragraph()
    if first:
        p.paragraph_format.first_line_indent = Pt(21)
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(text)
    font_run(r, "宋体", 10.5)
    return p


def bullet(doc, text):
    p = doc.add_paragraph(style="List Bullet")
    r = p.add_run(text)
    font_run(r, "宋体", 10.5)


def code(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Pt(18)
    p.paragraph_format.space_after = Pt(6)
    p_pr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), "F2F4F7")
    p_pr.append(shd)
    for line in text.splitlines():
        r = p.add_run(line + "\n")
        font_run(r, "Consolas", 8.5)


def build():
    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = Inches(0.9)
    sec.bottom_margin = Inches(0.9)
    sec.left_margin = Inches(0.9)
    sec.right_margin = Inches(0.9)

    styles = doc.styles
    styles["Normal"].font.name = "宋体"
    styles["Normal"]._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    styles["Normal"].font.size = Pt(10.5)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("江西理工大学应用科学学院信息工程系")
    font_run(r, "宋体", 18, True)
    doc.add_paragraph("\n")
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("《异构计算》实验报告")
    font_run(r, "黑体", 26, True)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("基于 NVIDIA CUDA 的 Qwen2.5-1.5B 推理软硬协同优化")
    font_run(r, "黑体", 16, True)
    doc.add_paragraph("\n")

    info = [
        ("课程名称", "异构计算"),
        ("实验题目", "基于 NVIDIA CUDA 的 Qwen2.5-1.5B 推理软硬协同优化"),
        ("学生姓名", "________________"),
        ("学号", "________________"),
        ("班级/专业", "________________"),
        ("指导教师", "________________"),
        ("完成日期", "2026 年 6 月 15 日"),
    ]
    t = doc.add_table(rows=len(info), cols=2)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, (a, b) in enumerate(info):
        cell_text(t.cell(i, 0), a, True, "D9EAF7")
        cell_text(t.cell(i, 1), b)
    borders(t)
    doc.add_page_break()

    heading(doc, "摘要")
    para(
        doc,
        "本实验面向 NVIDIA GeForce RTX 4060 Ti 16GB 平台，围绕本地 Qwen2.5-1.5B-Instruct 大语言模型推理任务，设计并实现了一套包含框架层推理、混合精度量化、性能瓶颈定位和底层 CUDA 算子优化的实验流程。实验使用 PyTorch + Transformers 作为 CUDA 支持的推理框架，在公开风格 JSONL 指令测试集上对 FP32、FP16、BF16 三种精度进行对比；进一步实现 W8A16 weight-only 量化，验证 INT8 权重压缩效果；最后使用独立 CUDA C++ 实现 RMSNorm two-kernel 与 fused-kernel 两种版本，对 Qwen 模型中高频出现的归一化算子进行底层优化。",
    )
    para(
        doc,
        "实验结果表明：FP16/BF16 相比 FP32 显存占用约降低 50%，decode 吞吐分别提升约 1.309 倍和 1.314 倍；INT8 weight-only 对 MLP down projection 层实现约 2 倍权重存储压缩；fused RMSNorm 相比 two-kernel RMSNorm 取得约 1.604 倍单算子加速。实验体现了从深度学习框架、数值精度、CUDA kernel 到 GPU 资源利用分析的软硬协同优化思路。",
    )
    para(doc, "关键词：异构计算；CUDA；大语言模型；Qwen2.5；混合精度；INT8 量化；RMSNorm；PyTorch Profiler", False)

    heading(doc, "一、实验目的")
    for item in [
        "掌握 CUDA 支持的深度学习推理框架在大语言模型推理中的使用方法。",
        "理解 FP32、FP16、BF16 与 INT8 weight-only 量化在显存占用、计算吞吐和数值误差方面的差异。",
        "学习使用 CUDA Event、PyTorch Profiler 与 Nsight Compute 等工具进行性能测量和瓶颈定位。",
        "面向 Qwen 模型中的 RMSNorm 高频算子，设计并实现 CUDA fused kernel，体现减少 kernel launch 和全局内存访问的底层优化思想。",
        "形成框架层、数值层、算子层相结合的软硬协同优化设计方案。",
    ]:
        bullet(doc, item)

    heading(doc, "二、实验环境")
    add_table(
        doc,
        ["类别", "配置"],
        [
            ["操作系统", "Windows 11"],
            ["GPU", "NVIDIA GeForce RTX 4060 Ti 16GB"],
            ["CUDA Toolkit", "CUDA 12.6"],
            ["Python 环境", r"C:\Users\xyz\.conda\envs\astra_internvl\python.exe"],
            ["PyTorch", "2.11.0+cu126"],
            ["Transformers", "5.8.0"],
            ["模型", "Qwen2.5-1.5B-Instruct，本地 HuggingFace 缓存"],
            ["性能工具", "CUDA Event、PyTorch Profiler、Nsight Compute 2024.3.2"],
        ],
    )
    para(doc, "RTX 4060 Ti 属于 Ada Lovelace 架构，支持 FP16/BF16/INT8 Tensor Core 加速。16GB 显存能够稳定运行 Qwen2.5-1.5B 的本地推理实验，并为 KV Cache、profiling 和自定义 CUDA kernel 测试保留空间。")

    heading(doc, "三、实验数据集与测试任务")
    para(doc, "为避免只使用单条手写 prompt 带来的偶然性，本实验构造了一个公开 instruction benchmark 风格的 JSONL 推理测试集。该测试集不用于训练，只用于性能评测，路径为 data/prompts_open.jsonl。测试集包含 16 条 prompt，覆盖 CUDA、LLM 推理、问答、数学和摘要任务。")
    add_table(doc, ["参数", "设置"], [["样本数量", "16"], ["Batch size", "2"], ["输出长度", "16 tokens"], ["Attention 实现", "PyTorch SDPA"], ["测试精度", "FP32、FP16、BF16"]])

    heading(doc, "四、实验原理")
    heading(doc, "4.1 LLM 推理阶段", 2)
    para(doc, "Decoder-only 大语言模型推理通常分为 prefill 和 decode 两个阶段。prefill 阶段一次性处理输入 prompt，矩阵乘规模较大，更容易发挥 Tensor Core 的计算吞吐；decode 阶段每次只生成一个 token，计算粒度较小，kernel launch、KV Cache 访问、归一化和 elementwise 小算子的开销占比上升。")
    heading(doc, "4.2 混合精度推理", 2)
    para(doc, "FP16/BF16 相比 FP32 使用更少的存储空间和内存带宽，并能映射到 NVIDIA Tensor Core，从而提高矩阵乘吞吐。本实验将 FP32 作为基线，比较 FP16/BF16 的吞吐和显存收益。")
    heading(doc, "4.3 INT8 W8A16 Weight-only 量化", 2)
    para(doc, "本实验采用 W8A16 量化，即权重为 INT8，激活保持 FP16。对 Linear 权重按输出通道进行对称量化：scale_i = max(abs(W_i)) / 127，W_int8_i = round(W_i / scale_i)。推理时使用 W_int8 * scale 近似恢复权重。")
    heading(doc, "4.4 RMSNorm 算子融合", 2)
    para(doc, "Qwen2.5 使用 RMSNorm 作为高频归一化算子，其公式为 y = x / sqrt(mean(x^2) + eps) * weight。two-kernel 实现需要先计算并写出 inv_rms，再由第二个 kernel 读取 inv_rms 并完成缩放；fused 实现则在一个 CUDA block 内完成平方和归约、rsqrt、乘权重和写回输出。")

    heading(doc, "五、实验设计与实现")
    para(doc, "实验总体分为三层：框架层使用 PyTorch + Transformers 加载 Qwen2.5-1.5B 并进行 FP32/FP16/BF16 推理；数值层实现 W8A16 weight-only 量化，分析权重压缩、误差和反量化开销；算子层使用 CUDA C++ 实现 two-kernel 与 fused RMSNorm，分析 kernel fusion 的收益。")
    code(doc, "PyTorch + Transformers 推理 -> FP32 baseline / FP16 / BF16\nPyTorch Profiler -> 定位 aten::linear、matmul、mm 与小算子热点\nW8A16 weight-only quantization -> per-channel INT8 weight + FP16 activation\nStandalone CUDA RMSNorm -> two-kernel vs fused-kernel benchmark")
    add_table(
        doc,
        ["文件", "作用"],
        [
            ["scripts/benchmark_inference.py", "执行 FP32/FP16/BF16 推理 benchmark"],
            ["scripts/profile_inference_bottleneck.py", "使用 PyTorch Profiler 定位热点算子"],
            ["scripts/weight_only_quant_demo.py", "实现 W8A16 weight-only 量化演示"],
            ["cuda_ext/standalone_rmsnorm.cu", "独立 CUDA C++ RMSNorm two-kernel 与 fused-kernel 实现"],
            ["data/prompts_open.jsonl", "16 条公开风格 instruction 测试样本"],
        ],
    )

    heading(doc, "六、实验步骤")
    for item in [
        "检查 CUDA、PyTorch、Transformers、模型缓存和 GPU 环境。",
        "构造公开风格 JSONL 推理测试集。",
        "在同一测试集上分别运行 FP32、FP16、BF16 推理 benchmark。",
        "使用 PyTorch Profiler 采集 BF16 推理热点算子。",
        "对 Qwen MLP down projection 层执行 W8A16 weight-only 量化实验。",
        "运行独立 CUDA C++ RMSNorm benchmark，对比 two-kernel 与 fused-kernel。",
        "汇总各项指标，分析混合精度、量化和算子融合效果。",
    ]:
        bullet(doc, item)

    heading(doc, "七、实验结果与分析")
    heading(doc, "7.1 FP32/FP16/BF16 推理结果", 2)
    add_table(
        doc,
        ["精度", "运行条目", "平均 Prefill/ms", "平均 Decode ms/step", "平均 Decode tokens/s", "峰值显存/GB"],
        [["FP32", "16", "39.45", "33.69", "59.37", "5.8256"], ["FP16", "16", "25.04", "25.75", "77.72", "2.9172"], ["BF16", "16", "24.68", "25.64", "78.05", "2.9172"]],
    )
    para(doc, "结果显示，FP16 和 BF16 的显存占用约为 FP32 的一半。在 decode 吞吐方面，FP16 相比 FP32 提升约 1.309 倍，BF16 相比 FP32 提升约 1.314 倍，说明 RTX 4060 Ti 上的 Tensor Core 与低精度数据格式能够有效提升 Qwen2.5-1.5B 的推理效率。")

    heading(doc, "7.2 性能瓶颈定位", 2)
    add_table(doc, ["指标", "结果"], [["Profiling 精度", "BF16"], ["Prefill latency", "31.02 ms"], ["Decode total latency", "199.03 ms / 8 tokens"], ["Decode average step latency", "24.88 ms"], ["Decode throughput", "40.19 tokens/s"]])
    add_table(doc, ["热点算子", "现象"], [["aten::linear", "CUDA total 约 108.943 ms，调用 1773 次"], ["aten::matmul", "CUDA total 约 101.929 ms，调用 1530 次"], ["aten::mm", "self CUDA 约 100.822 ms，调用 1017 次"], ["BF16 GEMV/GEMM kernel", "decode 阶段占据主要 CUDA 时间"], ["copy_/mul/to/cat/add", "小算子调用次数多，体现调度和访存开销"]])
    para(doc, "Profiler 结果说明，现有软件栈的瓶颈不仅来自矩阵乘，也来自 decode 阶段较细粒度工作负载带来的 kernel launch 和访存开销。因此，本实验选择 RMSNorm 这一每层反复出现的小算子作为 CUDA kernel fusion 优化目标。")

    heading(doc, "7.3 INT8 W8A16 量化结果", 2)
    add_table(doc, ["指标", "结果"], [["测试层", "model.layers.0.mlp.down_proj"], ["层形状", "1536 x 8960"], ["FP16 权重存储", "26.25 MB"], ["INT8 weight-only 存储", "13.1279 MB"], ["压缩率", "1.9996x"], ["max abs error", "0.5073"], ["mean abs error", "0.0204"], ["FP16 Linear", "0.6884 ms"], ["INT8 反量化 Linear", "1.0977 ms"]])
    para(doc, "量化结果表明，W8A16 weight-only 对该 Linear 层实现了接近 2 倍的权重存储压缩，平均绝对误差约为 0.0204。但当前实现采用显式反量化，即每次 forward 将 INT8 权重恢复为 FP16 后再调用普通 Linear，因此速度慢于原生 FP16 Linear。这说明量化必须与 fused dequant + GEMM 或 cuBLASLt/CUTLASS INT8 Tensor Core kernel 协同设计。")

    heading(doc, "7.4 CUDA RMSNorm 算子优化结果", 2)
    add_table(doc, ["实现", "平均耗时/ms", "近似带宽/GB/s", "误差"], [["Two-kernel RMSNorm", "0.016430", "287.63", "-"], ["Fused RMSNorm", "0.010245", "307.35", "0.00000000"]])
    para(doc, "在 rows=512、hidden=1536、repeat=200 的设置下，fused RMSNorm 相比 two-kernel RMSNorm 获得约 1.604 倍加速。该优化减少了一次 kernel launch，并避免了中间 inv_rms 的全局内存读写，验证了针对 decode 阶段高频小算子进行融合优化的有效性。")

    heading(doc, "八、问题与解决方案")
    add_table(
        doc,
        ["问题", "解决方案"],
        [
            ["Windows 下 PyTorch CUDA Extension 编译不稳定", "改用独立 CUDA C++ 程序实现 RMSNorm benchmark，避免 PyTorch JIT、Ninja、MSVC 编码和路径问题"],
            ["Nsight Compute 在当前会话中无法启动目标程序", "保留可复现 ncu 脚本，并使用 CUDA Event 与 PyTorch Profiler 作为主要性能证据"],
            ["INT8 量化后速度未提升", "分析原因是显式反量化未使用 INT8 Tensor Core，提出后续使用 cuBLASLt/CUTLASS fused kernel"],
            ["旧版 .doc 模板不便直接编辑", "按模板实验报告结构重建 DOCX，保留封面、实验目的、环境、步骤、结果和总结等栏目"],
        ],
    )

    heading(doc, "九、实验结论")
    para(doc, "本实验完成了从框架层到 CUDA 算子层的完整优化流程。首先，基于 PyTorch + Transformers 在 RTX 4060 Ti 16GB 上完成 Qwen2.5-1.5B-Instruct 的本地推理，并在公开风格指令测试集上建立 FP32 baseline；其次，验证 FP16/BF16 混合精度推理能够在基本保持推理流程不变的情况下，将显存占用降低约 50%，并将 decode 吞吐提升约 1.31 倍；再次，使用 W8A16 weight-only 量化验证了 INT8 权重压缩能力，同时指出朴素反量化实现无法直接带来速度收益；最后，通过独立 CUDA C++ 实现 fused RMSNorm，在 Qwen hidden size 1536 的配置下获得约 1.604 倍单算子加速。")
    para(doc, "实验结果说明，大语言模型推理优化不能只停留在应用层参数调整，而需要结合 GPU 硬件特性、Tensor Core 支持、显存带宽、kernel launch 开销和算子融合策略进行软硬协同设计。")

    heading(doc, "十、后续工作")
    for item in [
        "将独立 CUDA fused RMSNorm 封装为 PyTorch Extension 或 Triton kernel，进一步接入 Qwen 模型端到端推理链路。",
        "使用 Nsight Compute 在本机普通终端中采集 SM throughput、DRAM throughput、occupancy 等硬件计数器。",
        "引入 cuBLASLt 或 CUTLASS，实现 fused dequant + INT8 GEMM，从而让 W8A16 量化同时获得存储压缩和推理加速。",
        "扩展测试集规模和上下文长度，分别分析短 prompt、长上下文和不同 batch size 下的性能变化。",
    ]:
        bullet(doc, item)

    heading(doc, "附录：主要输出文件")
    add_table(
        doc,
        ["文件", "说明"],
        [
            ["outputs/full_dataset_inference_results_20260615.csv", "FP32/FP16/BF16 在公开测试集上的完整推理结果"],
            ["outputs/bottleneck_profile_bf16_cuda_table.txt", "PyTorch Profiler CUDA 热点表"],
            ["outputs/full_quant_results_20260615.csv", "INT8 W8A16 量化实验结果"],
            ["outputs/full_rmsnorm_standalone_20260615.txt", "独立 CUDA RMSNorm benchmark 结果"],
            ["outputs/FULL_EXPERIMENT_SUMMARY_20260615.md", "完整实验摘要"],
        ],
    )

    heading(doc, "指导教师评阅意见")
    for _ in range(5):
        para(doc, "________________________________________________________________________________", False)
    para(doc, "成绩：________________        指导教师签名：________________        日期：________________", False)

    for section in doc.sections:
        footer = section.footer.paragraphs[0]
        footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = footer.add_run("《异构计算》实验报告 - Qwen2.5 CUDA 推理优化")
        font_run(r, "宋体", 9)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    build()

