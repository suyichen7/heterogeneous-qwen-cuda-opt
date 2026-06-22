from pathlib import Path
from zipfile import ZipFile

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(r"C:\Users\xyz\Documents\New project\llm_cuda_optimization")
OUT = ROOT / "outputs" / "qwen25_cuda_report_expanded_utf8_fixed.docx"

BLACK = "000000"
BLUE = "0070C0"
GREEN = "008000"
HEADER = "1F4E79"


def set_run(run, font="宋体", size=10.5, bold=False, color=BLACK):
    run.font.name = font
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font)
    run.font.size = Pt(size)
    run.bold = bold
    run.font.color.rgb = RGBColor.from_string(color)


def para(doc, text="", color=BLACK, align=None, first_indent=True, size=10.5, bold=False):
    p = doc.add_paragraph()
    if align is not None:
        p.alignment = align
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.space_after = Pt(6)
    if first_indent:
        p.paragraph_format.first_line_indent = Pt(21)
    if text:
        r = p.add_run(text)
        set_run(r, size=size, bold=bold, color=color)
    return p


def heading(doc, text, level=1):
    p = doc.add_paragraph(style=f"Heading {level}")
    p.paragraph_format.space_before = Pt(10 if level == 1 else 6)
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(text)
    set_run(r, font="黑体", size=15 if level == 1 else 13, bold=True)
    return p


def bullet(doc, text, color=BLACK):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Pt(18)
    p.paragraph_format.first_line_indent = Pt(-9)
    p.paragraph_format.line_spacing = 1.2
    p.paragraph_format.space_after = Pt(3)
    r = p.add_run("• " + text)
    set_run(r, color=color)
    return p


def code(doc, text, color=BLACK):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Pt(18)
    p.paragraph_format.space_after = Pt(6)
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), "F2F4F7")
    p._p.get_or_add_pPr().append(shd)
    for line in text.splitlines():
        r = p.add_run(line + "\n")
        set_run(r, font="Consolas", size=8.5, color=color)


def shade(cell, fill):
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    cell._tc.get_or_add_tcPr().append(shd)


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


def set_cell(cell, text, header=False, color=BLACK):
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if len(str(text)) < 18 else WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run(str(text))
    set_run(r, size=9.2, bold=header, color="FFFFFF" if header else color)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    if header:
        shade(cell, HEADER)


def add_table(doc, headers, rows, color=BLACK):
    t = doc.add_table(rows=1, cols=len(headers))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = True
    for i, header in enumerate(headers):
        set_cell(t.rows[0].cells[i], header, header=True)
    for row in rows:
        cells = t.add_row().cells
        for i, value in enumerate(row):
            set_cell(cells[i], value, color=color)
    borders(t)
    doc.add_paragraph("")
    return t


def add_cover(doc):
    for _ in range(3):
        para(doc, "", first_indent=False)
    p = para(doc, "《异构计算》", align=WD_ALIGN_PARAGRAPH.CENTER, first_indent=False, size=26, bold=True)
    set_run(p.runs[0], font="黑体", size=26, bold=True)
    p = para(doc, "实验报告", align=WD_ALIGN_PARAGRAPH.CENTER, first_indent=False, size=26, bold=True)
    set_run(p.runs[0], font="黑体", size=26, bold=True)
    for _ in range(2):
        para(doc, "", first_indent=False)
    fields = [
        ("报告题目：", "基于 NVIDIA CUDA 的 Qwen2.5-1.5B 推理软硬协同优化"),
        ("院    系：", "________________"),
        ("学位类别：", "专硕 / 学硕"),
        ("学    科：", "________________"),
        ("姓    名：", "________________"),
        ("学    号：", "________________"),
        ("研究方向：", "异构计算与大模型推理优化"),
    ]
    for label, value in fields:
        p = para(doc, "", align=WD_ALIGN_PARAGRAPH.LEFT, first_indent=False)
        p.paragraph_format.left_indent = Pt(120)
        r = p.add_run(label)
        set_run(r, size=14, bold=True)
        r = p.add_run(value)
        set_run(r, size=14)
    for _ in range(3):
        para(doc, "", first_indent=False)
    p = para(doc, "北京工业大学", align=WD_ALIGN_PARAGRAPH.CENTER, first_indent=False, size=14, bold=True)
    set_run(p.runs[0], size=14, bold=True)
    para(doc, "二零二六年六月", align=WD_ALIGN_PARAGRAPH.CENTER, first_indent=False, size=14)
    doc.add_page_break()


def add_toc(doc):
    p = para(doc, "目 录", align=WD_ALIGN_PARAGRAPH.CENTER, first_indent=False, size=16, bold=True)
    set_run(p.runs[0], font="黑体", size=16, bold=True)
    lines = [
        "1 实验目的与要求\t1",
        "2 实验环境的配置\t2",
        "2.1 硬件与软件环境\t2",
        "2.2 模型、数据集与评价指标\t3",
        "2.3 CUDA 工具与组件\t3",
        "3 实验内容与实验步骤\t4",
        "3.1 总体实验路线\t4",
        "3.2 不同精度推理对比实验\t5",
        "3.3 W8A16 混合精度量化实验\t6",
        "3.4 性能瓶颈定位实验\t7",
        "3.5 CUDA RMSNorm 算子优化实验\t8",
        "4 实验结果及分析\t9",
        "4.1 实验结果总结\t9",
        "4.2 性能瓶颈与优化逻辑分析\t10",
        "4.3 实验局限性与改进方向\t11",
        "5 总结与展望\t12",
        "6 参考文献\t13",
    ]
    for line in lines:
        p = para(doc, line, first_indent=False)
        p.paragraph_format.space_after = Pt(2)
    doc.add_page_break()


def build():
    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = Inches(1)
    sec.bottom_margin = Inches(1)
    sec.left_margin = Inches(1)
    sec.right_margin = Inches(1)
    doc.styles["Normal"].font.name = "宋体"
    doc.styles["Normal"]._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    doc.styles["Normal"].font.size = Pt(10.5)

    add_cover(doc)

    heading(doc, "摘要", 1)
    para(doc, "本实验面向 NVIDIA GeForce RTX 4060 Ti 16GB 平台，围绕本地 Qwen2.5-1.5B-Instruct 大语言模型推理任务，设计并实现了一套包含框架层推理、不同精度推理对比、W8A16 混合精度量化、性能瓶颈定位和底层 CUDA 算子优化的实验流程。实验使用 PyTorch + Transformers 作为 CUDA 支持的推理框架，在公开风格 JSONL 指令测试集上分别测试 FP32、FP16、BF16 三种精度下的推理性能；进一步实现 W8A16 weight-only 量化，验证 INT8 权重与 FP16 激活组合带来的权重压缩效果；最后使用独立 CUDA C++ 实现 RMSNorm two-kernel 与 fused-kernel 两种版本，对 Qwen 模型中高频出现的归一化算子进行底层优化。")
    para(doc, "扩充标注说明：蓝色字体为本次新增内容，主要用于补充实验背景、瓶颈分析和优化因果链；深绿色字体为本次修改后的衔接性表述，用于使“推理测试—瓶颈定位—算子优化—效果验证”的逻辑更加连贯。", color=BLUE)
    para(doc, "本实验的核心思路是先在真实本地模型推理流程中观察性能表现，再利用 Profiler 分析 decode 阶段的主要耗时来源，最后选择 Transformer 中反复出现且具有访存敏感特征的 RMSNorm 作为底层 CUDA 优化对象。这样的路线能够避免只停留在应用层调用框架接口，而是把模型结构、GPU 硬件特性、CUDA kernel launch 开销和显存带宽利用率联系起来分析。", color=BLUE)
    para(doc, "实验结果表明：FP16/BF16 相比 FP32 显存占用约降低 50%，decode 吞吐分别提升约 1.309 倍和 1.314 倍；INT8 weight-only 对 MLP down projection 层实现约 2 倍权重存储压缩；fused RMSNorm 相比 two-kernel RMSNorm 取得约 1.604 倍单算子加速。整体实验覆盖框架调用、CUDA 库组件、Profiler 性能分析和自定义 CUDA kernel，实现了从模型推理到算子优化的软硬协同实验闭环。", color=GREEN)
    para(doc, "关键词：异构计算；CUDA；Qwen2.5；不同精度推理；W8A16；混合精度量化；RMSNorm；PyTorch Profiler", first_indent=False)
    doc.add_page_break()
    add_toc(doc)

    heading(doc, "1 实验目的与要求", 1)
    para(doc, "本实验围绕异构计算课程中“CUDA 支持的大模型系统优化”要求展开，目标是在本地 RTX 4060 Ti 16GB 显卡上完成一个可复现实验方案。实验不是简单调用大模型进行文本生成，而是从推理框架、数值精度、量化压缩、性能分析和 CUDA kernel 编写几个层面共同展开，体现软硬协同优化设计思想。")
    para(doc, "从课程要求看，本实验需要同时回答三个问题：第一，如何使用 CUDA 支持的深度学习框架完成真实模型推理；第二，如何结合 CUDA 支持的库、接口或自定义算子扩展现有软件栈；第三，如何利用调优工具定位性能瓶颈，并根据瓶颈提出能够落地的底层优化方案。", color=BLUE)
    for item in [
        "使用 PyTorch + Transformers 完成本地 Qwen2.5-1.5B-Instruct 推理实验。",
        "在同一公开风格指令测试集上进行 FP32、FP16、BF16 不同精度推理对比，分析吞吐、延迟和显存占用。",
        "实现 W8A16 weight-only 混合精度量化，验证 INT8 权重与 FP16 激活组合对权重存储和误差的影响。",
        "使用 PyTorch Profiler 定位现有推理软件栈中的性能热点，提出针对高频小算子的 CUDA 融合优化方案。",
        "使用 CUDA C++ 实现 RMSNorm two-kernel 与 fused-kernel，对比 kernel fusion 对访存和 kernel launch 开销的优化效果。",
    ]:
        bullet(doc, item)
    para(doc, "本实验的预期结论不是单纯追求某一个指标最高，而是通过多组实验说明：大模型推理性能由模型精度、显存占用、矩阵乘效率、小算子调度开销和内存访问模式共同决定。只有把框架层和底层 CUDA 算子层结合起来，才能形成较完整的系统优化思路。", color=BLUE)

    heading(doc, "2 实验环境的配置", 1)
    heading(doc, "2.1 硬件与软件环境", 2)
    add_table(doc, ["项目", "配置"], [
        ["GPU", "NVIDIA GeForce RTX 4060 Ti 16GB，Ada Lovelace 架构"],
        ["操作系统", "Windows 11"],
        ["CUDA Toolkit", "CUDA 12.6"],
        ["编译工具", "Visual Studio 2022 Build Tools + nvcc"],
        ["Python 环境", "Conda 环境 astra_internvl"],
        ["深度学习框架", "PyTorch CUDA 版本 + Hugging Face Transformers"],
        ["模型", "本地 Qwen2.5-1.5B-Instruct"],
    ])
    para(doc, "RTX 4060 Ti 16GB 具备较大的显存容量，适合在单卡本地环境中运行 1.5B 级别语言模型。该显卡支持 FP16/BF16 Tensor Core 计算，也支持 INT8 相关加速路径，因此适合用于验证低精度推理、量化压缩和 CUDA kernel 融合优化。", color=BLUE)

    heading(doc, "2.2 模型、数据集与评价指标", 2)
    para(doc, "模型选用本地已有的 Qwen2.5-1.5B-Instruct。该模型规模适中，能够在 16GB 显存内完成 FP32、FP16、BF16 推理对比，同时其 hidden size=1536，便于设计与模型结构匹配的 RMSNorm CUDA benchmark。")
    para(doc, "数据集使用项目中构造的公开风格 JSONL 指令测试集 data/prompts_open.jsonl，共 16 条样本。样本覆盖事实问答、代码解释、数学推理、文本改写和安全建议等常见指令类型，用于保证推理测试不是单一 prompt 的偶然结果。", color=BLUE)
    add_table(doc, ["指标", "含义"], [
        ["prefill latency", "处理输入 prompt 阶段的平均耗时"],
        ["decode latency", "逐 token 生成阶段的平均单步耗时"],
        ["decode tokens/s", "decode 阶段每秒生成 token 数，反映交互式推理速度"],
        ["peak memory", "推理过程中的峰值 GPU 显存占用"],
        ["max/mean abs error", "量化或算子优化前后数值误差"],
        ["GB/s", "RMSNorm benchmark 中估算的有效显存带宽"],
    ], color=BLUE)
    para(doc, "在 LLM 推理中，prefill 更接近批量矩阵计算，decode 则常表现为小 batch、逐 token 的重复计算。两者的性能瓶颈并不完全相同，因此实验分别记录 prefill 与 decode 指标，避免只用总耗时掩盖阶段差异。", color=BLUE)

    heading(doc, "2.3 CUDA 工具与组件", 2)
    para(doc, "框架层使用 PyTorch + Transformers 调用 CUDA 后端完成模型推理；数值层实现 W8A16 weight-only 量化；算子层使用 CUDA Runtime 和 CUDA C++ 编写独立 RMSNorm kernel；调优层使用 CUDA Event、PyTorch Profiler 和 Nsight Compute 脚本进行性能分析。")
    para(doc, "其中 PyTorch 负责模型加载、张量管理和框架级 CUDA 调度；CUDA Event 用于在自定义 benchmark 中获得较稳定的 kernel 时间；PyTorch Profiler 用于定位端到端推理中的 ATen 操作和 CUDA kernel 热点；nvcc 与 MSVC 共同完成 Windows 平台下的 CUDA C++ 编译。", color=BLUE)

    heading(doc, "3 实验内容与实验步骤", 1)
    heading(doc, "3.1 总体实验路线", 2)
    para(doc, "本实验按照“基线测量—数值优化—瓶颈定位—底层优化—结果解释”的顺序推进。首先在 PyTorch/Transformers 框架下获得不同精度推理的基线结果；然后对模型中典型 Linear 层进行 W8A16 weight-only 量化，观察权重压缩与误差；随后对 BF16 推理进行 profiling，找出 decode 阶段的热点；最后基于热点现象实现 RMSNorm fused kernel，验证算子融合的优化效果。", color=BLUE)
    code(doc, "实验流程：\n1. 加载 Qwen2.5-1.5B-Instruct 和 JSONL prompt 数据集\n2. 分别运行 FP32 / FP16 / BF16 推理并记录延迟、吞吐和显存\n3. 对 MLP down_proj 层实施 W8A16 weight-only 量化\n4. 使用 PyTorch Profiler 定位 BF16 推理热点\n5. 编写 CUDA RMSNorm two-kernel 与 fused-kernel benchmark\n6. 对比结果并分析软硬协同优化关系", color=BLUE)
    para(doc, "这一路线中，前两步给出应用层和数值层现象，第三步说明现有软件栈的性能瓶颈，第四步和第五步则进入 CUDA kernel 层面验证优化思路。由此可以形成从实验观察到工程实现的闭环。", color=GREEN)

    heading(doc, "3.2 不同精度推理对比实验", 2)
    para(doc, "分别以 FP32、FP16、BF16 加载模型，在相同的 16 条 prompt、batch size=2、输出长度 16 tokens 的条件下测量 prefill latency、decode latency、decode tokens/s 和峰值显存，用于比较不同精度配置下的推理性能和资源占用差异。")
    para(doc, "FP32 作为高精度基线，能够反映未使用低精度 Tensor Core 优势时的显存和吞吐表现；FP16 与 BF16 则更贴近当前大模型推理中的常见部署方式。通过控制 prompt、batch size 和生成长度不变，实验可以把主要差异归因到数值精度和框架调用的 CUDA 计算路径。", color=BLUE)

    heading(doc, "3.3 W8A16 混合精度量化实验", 2)
    para(doc, "选择 Qwen 模型中的 model.layers.0.mlp.down_proj 层，对权重进行 per-output-channel INT8 对称量化，激活保持 FP16，形成 W8A16 weight-only 量化。该实验在一次 Linear 计算链路中同时涉及 INT8 权重、scale 和 FP16 激活，因此属于混合精度量化实验。")
    code(doc, "scale_i = max(abs(W_i)) / 127\nW_int8_i = round(W_i / scale_i)\nY = X_fp16 @ dequant(W_int8)")
    para(doc, "本实验选择 down_proj 层，是因为 MLP 投影层参数量较大，权重存储压缩效果更明显。weight-only 量化保留激活为 FP16，有利于降低激活量化带来的误差风险，也符合许多推理框架中“权重量化、激活保持较高精度”的工程思路。", color=BLUE)
    para(doc, "需要注意的是，朴素 W8A16 实现如果先把 INT8 权重显式反量化为 FP16 再调用普通 Linear，并不能充分利用 INT8 Tensor Core。因此本实验把它作为量化压缩与误差验证，同时用结果说明量化要想获得速度收益，必须进一步结合 cuBLASLt、CUTLASS 或自定义 fused dequant GEMM。", color=BLUE)

    heading(doc, "3.4 性能瓶颈定位实验", 2)
    para(doc, "使用 PyTorch Profiler 对 BF16 推理进行 profiling，观察 CUDA 时间主要集中在哪些 ATen 操作和 CUDA kernel 中。重点分析 prefill 与 decode 阶段差异，以及 decode 阶段大量小算子和 GEMV/GEMM kernel 对性能的影响。")
    para(doc, "瓶颈定位的目的不是简单列出耗时最高的算子，而是判断当前推理流程中哪些开销可以通过底层优化改善。对于 LLM decode 阶段，每生成一个 token 都会重复调用注意力、MLP、归一化、残差连接和采样等操作。即使单个小算子耗时不高，大量 kernel launch 和全局内存读写也会累积成明显开销。", color=BLUE)
    para(doc, "Profiler 结果显示，矩阵乘相关操作仍然占据主要 CUDA 时间，但 copy_、mul、to、cat、add 等小算子调用频繁，说明 decode 阶段同时存在计算密集型与访存/调度开销。由于 RMSNorm 在每层 Transformer 中反复出现，且包含归约、rsqrt、乘权重和写回等步骤，因此适合作为本实验的底层融合优化对象。", color=GREEN)

    heading(doc, "3.5 CUDA RMSNorm 算子优化实验", 2)
    para(doc, "基于 Qwen2.5 的 hidden size=1536，使用独立 CUDA C++ 程序实现 two-kernel RMSNorm 和 fused RMSNorm。fused 版本在一个 kernel 内完成平方和归约、rsqrt、乘权重和写回输出，减少一次 kernel launch 和中间全局内存读写。RMSNorm 算子内部使用 FP16 输入/输出、FP32 中间累加，也体现了局部混合精度计算。")
    para(doc, "two-kernel 版本先计算每一行 hidden 向量的平方均值，再由第二个 kernel 完成归一化和权重缩放。该实现结构清晰，但需要写出中间 rms 数据，并发生两次 kernel launch。fused 版本把归约和归一化合并到单个 kernel 内部，使用 shared memory 进行块内归约，从而减少全局内存访问和调度开销。", color=BLUE)
    code(doc, "RMSNorm(x) = x / sqrt(mean(x^2) + eps) * weight\n优化前：kernel1 计算 mean(x^2)，kernel2 归一化并写回\n优化后：单个 fused kernel 完成归约、rsqrt、乘权重和写回")
    para(doc, "该优化虽然是在独立 benchmark 中完成，但其 hidden size、数据类型和计算形式都按照 Qwen2.5 模型结构设计，因此可以作为后续接入端到端推理框架的算子级验证。", color=GREEN)

    heading(doc, "4 实验结果及分析", 1)
    heading(doc, "4.1 实验结果总结", 2)
    add_table(doc, ["精度", "平均 prefill/ms", "平均 decode/ms", "decode tokens/s", "峰值显存/GB"], [
        ["FP32", "39.45", "33.69", "59.37", "5.8256"],
        ["FP16", "25.04", "25.75", "77.72", "2.9172"],
        ["BF16", "24.68", "25.64", "78.05", "2.9172"],
    ])
    add_table(doc, ["实验项", "关键结果"], [
        ["FP16 vs FP32", "decode 吞吐提升约 1.309 倍，显存约降低 50%"],
        ["BF16 vs FP32", "decode 吞吐提升约 1.314 倍，显存约降低 50%"],
        ["W8A16 weight-only", "权重从 26.25 MB 降至 13.1279 MB，压缩约 1.9996 倍"],
        ["量化误差", "max abs error=0.5073，mean abs error=0.0204"],
        ["RMSNorm fused kernel", "0.010245 ms，相比 two-kernel 加速约 1.604 倍"],
    ])
    para(doc, "从不同精度推理结果看，FP16 和 BF16 的显存占用几乎相同，均约为 FP32 的一半。这符合权重和主要激活张量从 32 bit 降至 16 bit 后的理论趋势。吞吐方面，FP16/BF16 的 decode tokens/s 明显高于 FP32，说明在 RTX 4060 Ti 上使用低精度 Tensor Core 能够有效提升推理效率。", color=BLUE)
    para(doc, "BF16 与 FP16 的吞吐非常接近，说明在该模型规模、batch size 和生成长度下，两者的性能差异不明显。BF16 的优势主要在于指数范围更大，数值稳定性更好；FP16 则在部分硬件和算子路径上具有更成熟的优化生态。", color=BLUE)

    heading(doc, "4.2 性能瓶颈与优化逻辑分析", 2)
    para(doc, "不同精度推理对比结果表明，FP16 和 BF16 的峰值显存约为 FP32 的一半。在 decode 吞吐方面，FP16 相比 FP32 提升约 1.309 倍，BF16 相比 FP32 提升约 1.314 倍。这说明低精度推理能够有效降低显存压力并提升 Tensor Core 利用率。")
    para(doc, "Profiler 结果显示，热点主要集中在 aten::linear、aten::matmul、aten::mm 以及 BF16 GEMV/GEMM kernel，同时 copy_、mul、to、cat、add 等小算子调用频繁。该结果说明 decode 阶段不仅受矩阵乘影响，也受到 kernel launch 和访存开销影响，因此选择 RMSNorm 作为优化对象具有合理性。", color=GREEN)
    add_table(doc, ["热点算子", "现象"], [
        ["aten::linear", "self CUDA 约 202.708 ms，调用 768 次"],
        ["aten::matmul", "self CUDA 约 83.230 ms，调用 1017 次"],
        ["aten::mm", "self CUDA 约 100.822 ms，调用 1017 次"],
        ["BF16 GEMV/GEMM kernel", "decode 阶段占据主要 CUDA 时间"],
        ["copy_/mul/to/cat/add", "小算子调用次数多，体现调度和访存开销"],
    ])
    para(doc, "性能瓶颈到优化方案的关系可以概括为：矩阵乘属于主要计算热点，应优先依赖 PyTorch、cuBLAS/cuBLASLt 和 Tensor Core 等成熟库；而 RMSNorm、elementwise、类型转换和残差相关操作属于高频轻量算子，单次耗时较小但调用次数多，更适合通过 kernel fusion 降低 launch 次数和中间显存读写。", color=BLUE)
    para(doc, "因此，本实验没有重新实现大型 GEMM，而是选择 RMSNorm 作为底层算子优化对象。这个选择符合工程实践：对于大模型推理系统，矩阵乘通常由高度优化的库负责，小算子融合和访存优化则是自定义 CUDA kernel 更容易发挥作用的方向。", color=BLUE)
    para(doc, "W8A16 weight-only 量化将权重存储从 26.25 MB 降至 13.1279 MB，接近理论 2 倍压缩。但朴素实现中需要显式反量化，未使用 INT8 Tensor Core fused GEMM，因此速度慢于 FP16 Linear。这说明量化优化必须与底层算子库或自定义 kernel 协同设计。")
    para(doc, "CUDA RMSNorm 实验中，fused kernel 相比 two-kernel 取得约 1.604 倍加速，验证了减少中间全局内存访问和 kernel launch 的有效性。结合 Profiler 中观察到的小算子调用频繁现象，可以认为该优化方向与当前推理瓶颈具有一致性。", color=GREEN)

    heading(doc, "4.3 实验局限性与改进方向", 2)
    para(doc, "本实验已经完成了从性能观测到 CUDA 算子级优化的闭环，但仍存在一定局限。首先，fused RMSNorm 目前以独立 CUDA C++ benchmark 的形式验证，还没有封装为 PyTorch Extension 或 Triton kernel 接入完整 Qwen 推理流程，因此它证明的是关键算子的局部加速，而不是端到端 tokens/s 的直接提升。", color=BLUE)
    para(doc, "其次，W8A16 量化实验采用显式反量化实现，主要用于验证存储压缩和误差，不代表高性能 INT8 推理的最终实现。真正的部署级优化应将 dequant 与 GEMM 融合，避免把 INT8 权重恢复为完整 FP16 权重后再计算。", color=BLUE)
    para(doc, "后续可以将 fused RMSNorm 封装为 PyTorch Extension，并替换模型中的 RMSNorm 模块，重新测量端到端 prefill/decode 指标；也可以使用 CUTLASS 或 cuBLASLt 实现 fused dequant + INT8 GEMM，使 W8A16 量化同时获得显存压缩和速度收益。", color=BLUE)

    heading(doc, "5 总结与展望", 1)
    para(doc, "本实验完成了从框架层到 CUDA 算子层的完整优化流程。框架层基于 PyTorch + Transformers 完成 Qwen2.5-1.5B 的不同精度推理对比；数值层通过 W8A16 weight-only 量化将 INT8 权重与 FP16 激活组合使用；算子层通过 FP16 输入/输出、FP32 累加的 fused RMSNorm kernel 实现底层优化。实验结果体现了结合 GPU 硬件特性、Tensor Core、显存带宽、kernel launch 开销和算子融合策略的软硬协同优化思想。")
    para(doc, "从实验逻辑上看，本项目并不是孤立地展示几组性能数据，而是先通过不同精度推理建立基线，再通过 Profiler 发现 decode 阶段存在矩阵乘热点和高频小算子开销，最后用 RMSNorm fused kernel 验证底层算子融合能够提升关键算子性能。这样的流程能够较好地体现“发现问题—定位原因—提出方案—实现验证”的系统优化方法。", color=GREEN)
    para(doc, "后续工作包括：将独立 CUDA fused RMSNorm 封装为 PyTorch Extension 或 Triton kernel 并接入 Qwen 端到端推理；使用 cuBLASLt 或 CUTLASS 实现 fused dequant + INT8 GEMM；在更长上下文和更大 batch size 下继续分析 prefill 与 decode 阶段性能变化；在本机普通终端中使用 Nsight Compute 采集 SM throughput、DRAM throughput 和 occupancy 等硬件计数器。")
    para(doc, "如果继续扩展为完整课程作品，可以进一步加入端到端替换实验：在模型 forward 中替换 RMSNorm 后重新统计 tokens/s，并与当前独立 benchmark 结果对应起来。这样可以从“算子级优化有效”进一步推进到“系统级推理性能提升”，使实验结论更强。", color=BLUE)

    heading(doc, "6 参考文献", 1)
    for ref in [
        "[1] NVIDIA. CUDA C++ Programming Guide.",
        "[2] NVIDIA. Nsight Compute User Guide.",
        "[3] PyTorch Documentation. CUDA semantics and torch.profiler.",
        "[4] Hugging Face Transformers Documentation.",
        "[5] Qwen Team. Qwen2.5 Technical Report and Model Documentation.",
        "[6] NVIDIA CUTLASS Documentation: CUDA Templates for Linear Algebra Subroutines.",
    ]:
        para(doc, ref, first_indent=False)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    return OUT


if __name__ == "__main__":
    out = build()
    with ZipFile(out) as z:
        bad = z.testzip()
    doc = Document(out)
    text = "\n".join(
        [p.text for p in doc.paragraphs]
        + [p.text for t in doc.tables for r in t.rows for c in r.cells for p in c.paragraphs]
    )
    print(out)
    print("size", out.stat().st_size, "zip_ok", bad is None, "paragraphs", len(doc.paragraphs), "tables", len(doc.tables))
    print("question_marks", text.count("?"))
    print("cjk_chars", sum("\u4e00" <= ch <= "\u9fff" for ch in text))
    print("has_title", "异构计算" in text)
    print("has_logic", "发现问题—定位原因—提出方案—实现验证" in text)
