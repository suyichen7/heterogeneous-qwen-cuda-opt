from __future__ import annotations
from pathlib import Path
from copy import deepcopy
from docx import Document
from docx.shared import Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(r'C:\Users\xyz\Documents\New project\llm_cuda_optimization')
TEMPLATE = ROOT / 'outputs' / 'teacher_template.docx'
OUT = ROOT / 'outputs' / '《异构计算》实验报告_Qwen2.5_CUDA优化_按模板.docx'


def clear_body(doc: Document):
    body = doc._body._element
    for child in list(body):
        if child.tag.endswith('sectPr'):
            continue
        body.remove(child)


def font_run(run, name='宋体', size=10.5, bold=False, color=None):
    run.font.name = name
    run._element.rPr.rFonts.set(qn('w:eastAsia'), name)
    run.font.size = Pt(size)
    run.bold = bold
    if color:
        run.font.color.rgb = RGBColor.from_string(color)


def para(doc, text='', style=None, align=None, first_indent=False):
    p = doc.add_paragraph(style=style) if style else doc.add_paragraph()
    if align is not None:
        p.alignment = align
    if first_indent:
        p.paragraph_format.first_line_indent = Pt(21)
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.space_after = Pt(6)
    if text:
        r = p.add_run(text)
        font_run(r)
    return p


def h(doc, text, level):
    p = doc.add_paragraph(style=f'Heading {level}')
    r = p.add_run(text)
    font_run(r, '黑体', 15 if level == 1 else 13 if level == 2 else 12, True)
    return p


def bullet(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Pt(18)
    p.paragraph_format.first_line_indent = Pt(-9)
    r = p.add_run('• ' + text)
    font_run(r)


def code(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Pt(18)
    p.paragraph_format.space_after = Pt(6)
    p_pr = p._p.get_or_add_pPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:fill'), 'F2F4F7')
    p_pr.append(shd)
    for line in text.splitlines():
        r = p.add_run(line + '\n')
        font_run(r, 'Consolas', 8.5)


def shade(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:fill'), fill)
    tc_pr.append(shd)


def borders(table):
    tbl_pr = table._tbl.tblPr
    b = OxmlElement('w:tblBorders')
    for edge in ['top', 'left', 'bottom', 'right', 'insideH', 'insideV']:
        e = OxmlElement('w:' + edge)
        e.set(qn('w:val'), 'single')
        e.set(qn('w:sz'), '6')
        e.set(qn('w:space'), '0')
        e.set(qn('w:color'), 'A6A6A6')
        b.append(e)
    tbl_pr.append(b)


def cell_text(cell, text, bold=False, fill=None):
    cell.text = ''
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if len(str(text)) < 18 else WD_ALIGN_PARAGRAPH.LEFT
    r = p.add_run(str(text))
    font_run(r, size=9.5, bold=bold, color='FFFFFF' if fill == '1F4E79' else None)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    if fill:
        shade(cell, fill)


def table(doc, headers, rows):
    t = doc.add_table(rows=1, cols=len(headers))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = True
    for i, header in enumerate(headers):
        cell_text(t.rows[0].cells[i], header, True, '1F4E79')
    for row in rows:
        cells = t.add_row().cells
        for i, value in enumerate(row):
            cell_text(cells[i], value)
    borders(t)
    doc.add_paragraph('')
    return t


def add_cover(doc):
    for _ in range(3):
        para(doc)
    p = para(doc, '《异构计算》', align=WD_ALIGN_PARAGRAPH.CENTER)
    font_run(p.runs[0], '黑体', 26, True)
    p = para(doc, '实验报告', align=WD_ALIGN_PARAGRAPH.CENTER)
    font_run(p.runs[0], '黑体', 26, True)
    for _ in range(2):
        para(doc)
    fields = [
        ('报告题目：', '基于 NVIDIA CUDA 的 Qwen2.5-1.5B 推理软硬协同优化'),
        ('院    系：', '________________'),
        ('学位类别：', '专硕 / 学硕'),
        ('学    科：', '________________'),
        ('姓    名：', '________________'),
        ('学    号：', '________________'),
        ('研究方向：', '异构计算与大模型推理优化'),
    ]
    for label, value in fields:
        p = para(doc, '', align=WD_ALIGN_PARAGRAPH.LEFT)
        p.paragraph_format.left_indent = Pt(130)
        r = p.add_run(label)
        font_run(r, '宋体', 14, True)
        r = p.add_run(value)
        font_run(r, '宋体', 14)
    for _ in range(3):
        para(doc)
    p = para(doc, '北京工业大学', align=WD_ALIGN_PARAGRAPH.CENTER)
    font_run(p.runs[0], '宋体', 14, True)
    p = para(doc, '二零二六年六月', align=WD_ALIGN_PARAGRAPH.CENTER)
    font_run(p.runs[0], '宋体', 14)
    doc.add_page_break()


def add_toc_placeholder(doc):
    p = para(doc, '目 录', style='TOC Heading', align=WD_ALIGN_PARAGRAPH.CENTER)
    if p.runs:
        font_run(p.runs[0], '黑体', 16, True)
    toc_lines = [
        '1 实验目的与要求	1',
        '2 实验环境的配置	2',
        '2.1 硬件与软件环境	2',
        '2.2 模型与数据集	3',
        '2.3 CUDA 工具与组件	3',
        '3 实验内容与实验步骤	4',
        '3.1 不同精度推理对比实验	4',
        '3.2 W8A16 混合精度量化实验	5',
        '3.3 性能瓶颈定位实验	6',
        '3.4 CUDA RMSNorm 算子优化实验	7',
        '4 实验结果及分析	8',
        '4.1 实验结果总结	8',
        '4.2 实验结果分析	9',
        '5 总结与展望	10',
        '6 参考文献	11',
    ]
    for line in toc_lines:
        para(doc, line, style='toc 1' if line[0].isdigit() and line[1] == ' ' else None, first_indent=False)
    doc.add_page_break()


def build():
    doc = Document(TEMPLATE)
    clear_body(doc)
    styles = doc.styles
    styles['Normal'].font.name = '宋体'
    styles['Normal']._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    styles['Normal'].font.size = Pt(10.5)

    add_cover(doc)

    h(doc, '摘要', 2)
    para(doc, '本实验面向 NVIDIA GeForce RTX 4060 Ti 16GB 平台，围绕本地 Qwen2.5-1.5B-Instruct 大语言模型推理任务，设计并实现了一套包含框架层推理、不同精度推理对比、W8A16 混合精度量化、性能瓶颈定位和底层 CUDA 算子优化的实验流程。实验使用 PyTorch + Transformers 作为 CUDA 支持的推理框架，在公开风格 JSONL 指令测试集上分别测试 FP32、FP16、BF16 三种精度下的推理性能；进一步实现 W8A16 weight-only 量化，验证 INT8 权重与 FP16 激活组合带来的权重压缩效果；最后使用独立 CUDA C++ 实现 RMSNorm two-kernel 与 fused-kernel 两种版本，对 Qwen 模型中高频出现的归一化算子进行底层优化。', first_indent=True)
    para(doc, '实验结果表明：FP16/BF16 相比 FP32 显存占用约降低 50%，decode 吞吐分别提升约 1.309 倍和 1.314 倍；INT8 weight-only 对 MLP down projection 层实现约 2 倍权重存储压缩；fused RMSNorm 相比 two-kernel RMSNorm 取得约 1.604 倍单算子加速。整体实验覆盖框架调用、CUDA 库组件、Profiler 性能分析和自定义 CUDA kernel，实现了从模型推理到算子优化的软硬协同实验闭环。', first_indent=True)
    para(doc, '关键词：异构计算；CUDA；Qwen2.5；不同精度推理；W8A16；混合精度量化；RMSNorm；PyTorch Profiler', first_indent=False)
    doc.add_page_break()
    add_toc_placeholder(doc)

    h(doc, '1 实验目的与要求', 1)
    for item in [
        '使用 CUDA 支持的深度学习推理框架 PyTorch + Transformers 完成本地 Qwen2.5-1.5B-Instruct 推理实验。',
        '在同一公开风格指令测试集上进行 FP32、FP16、BF16 不同精度推理对比，分析吞吐、延迟和显存占用。',
        '实现 W8A16 weight-only 混合精度量化，验证 INT8 权重与 FP16 激活组合对权重存储和误差的影响。',
        '使用 PyTorch Profiler 定位现有推理软件栈中的性能热点，提出针对高频小算子的 CUDA 融合优化方案。',
        '使用 CUDA C++ 实现 RMSNorm two-kernel 与 fused-kernel，对比 kernel fusion 对访存和 kernel launch 开销的优化效果。',
    ]:
        bullet(doc, item)

    h(doc, '2 实验环境的配置', 1)
    h(doc, '2.1 硬件与软件环境', 2)
    table(doc, ['类别', '配置'], [
        ['操作系统', 'Windows 11'],
        ['GPU', 'NVIDIA GeForce RTX 4060 Ti 16GB'],
        ['CUDA Toolkit', 'CUDA 12.6'],
        ['Python 环境', r'C:\Users\xyz\.conda\envs\astra_internvl\python.exe'],
        ['PyTorch', '2.11.0+cu126'],
        ['Transformers', '5.8.0'],
        ['性能工具', 'CUDA Event、PyTorch Profiler、Nsight Compute 2024.3.2'],
    ])
    para(doc, 'RTX 4060 Ti 属于 Ada Lovelace 架构，支持 FP16、BF16 和 INT8 Tensor Core 加速。16GB 显存能够稳定运行 Qwen2.5-1.5B 的本地推理，并为 KV Cache、profiling 和自定义 CUDA kernel 测试保留空间。', first_indent=True)

    h(doc, '2.2 模型与数据集', 2)
    table(doc, ['项目', '说明'], [
        ['模型', 'Qwen2.5-1.5B-Instruct，本地 HuggingFace 缓存'],
        ['测试集', 'data/prompts_open.jsonl'],
        ['样本数量', '16 条 instruction benchmark 风格 prompt'],
        ['任务类型', 'CUDA、LLM 推理、问答、数学、摘要'],
        ['用途', '仅用于推理性能评测，不用于训练'],
    ])

    h(doc, '2.3 CUDA 工具与组件', 2)
    para(doc, '框架层使用 PyTorch + Transformers 调用 CUDA 后端完成模型推理；数值层实现 W8A16 weight-only 量化；算子层使用 CUDA Runtime 和 CUDA C++ 编写独立 RMSNorm kernel；调优层使用 CUDA Event、PyTorch Profiler 和 Nsight Compute 脚本进行性能分析。', first_indent=True)

    h(doc, '3 实验内容与实验步骤', 1)
    h(doc, '3.1 不同精度推理对比实验', 2)
    para(doc, '分别以 FP32、FP16、BF16 加载模型，在相同的 16 条 prompt、batch size=2、输出长度 16 tokens 的条件下测量 prefill latency、decode latency、decode tokens/s 和峰值显存，用于比较不同精度配置下的推理性能和资源占用差异。', first_indent=True)

    h(doc, '3.2 W8A16 混合精度量化实验', 2)
    para(doc, '选择 Qwen 模型中的 model.layers.0.mlp.down_proj 层，对权重进行 per-output-channel INT8 对称量化，激活保持 FP16，形成 W8A16 weight-only 量化。该实验在一次 Linear 计算链路中同时涉及 INT8 权重、scale 和 FP16 激活，因此属于混合精度量化实验。', first_indent=True)
    code(doc, 'scale_i = max(abs(W_i)) / 127\nW_int8_i = round(W_i / scale_i)\nY = X_fp16 @ dequant(W_int8)')

    h(doc, '3.3 性能瓶颈定位实验', 2)
    para(doc, '使用 PyTorch Profiler 对 BF16 推理进行 profiling，观察 CUDA 时间主要集中在哪些 ATen 操作和 CUDA kernel 中。重点分析 prefill 与 decode 阶段差异，以及 decode 阶段大量小算子和 GEMV/GEMM kernel 对性能的影响。', first_indent=True)

    h(doc, '3.4 CUDA RMSNorm 算子优化实验', 2)
    para(doc, '基于 Qwen2.5 的 hidden size=1536，使用独立 CUDA C++ 程序实现 two-kernel RMSNorm 和 fused RMSNorm。fused 版本在一个 kernel 内完成平方和归约、rsqrt、乘权重和写回输出，减少一次 kernel launch 和中间全局内存读写。RMSNorm 算子内部使用 FP16 输入/输出、FP32 中间累加，也体现了局部混合精度计算。', first_indent=True)

    h(doc, '4 实验结果及分析', 1)
    h(doc, '4.1 实验结果总结', 2)
    table(doc, ['精度', '运行条目', '平均 Prefill/ms', '平均 Decode ms/step', '平均 Decode tokens/s', '峰值显存/GB'], [
        ['FP32', '16', '39.45', '33.69', '59.37', '5.8256'],
        ['FP16', '16', '25.04', '25.75', '77.72', '2.9172'],
        ['BF16', '16', '24.68', '25.64', '78.05', '2.9172'],
    ])
    table(doc, ['量化指标', '结果'], [
        ['测试层', 'model.layers.0.mlp.down_proj'],
        ['层形状', '1536 x 8960'],
        ['FP16 权重存储', '26.25 MB'],
        ['INT8 weight-only 存储', '13.1279 MB'],
        ['压缩率', '1.9996x'],
        ['mean abs error', '0.0204'],
        ['FP16 Linear', '0.6884 ms'],
        ['INT8 反量化 Linear', '1.0977 ms'],
    ])
    table(doc, ['RMSNorm 实现', '平均耗时/ms', '近似带宽/GB/s', '误差'], [
        ['Two-kernel RMSNorm', '0.016430', '287.63', '-'],
        ['Fused RMSNorm', '0.010245', '307.35', '0.00000000'],
    ])

    h(doc, '4.2 实验结果分析', 2)
    para(doc, '不同精度推理对比结果表明，FP16 和 BF16 的峰值显存约为 FP32 的一半。在 decode 吞吐方面，FP16 相比 FP32 提升约 1.309 倍，BF16 相比 FP32 提升约 1.314 倍。这说明低精度推理能够有效降低显存压力并提升 Tensor Core 利用率。', first_indent=True)
    para(doc, 'Profiler 结果显示，热点主要集中在 aten::linear、aten::matmul、aten::mm 以及 BF16 GEMV/GEMM kernel，同时 copy_、mul、to、cat、add 等小算子调用频繁。该结果说明 decode 阶段不仅受矩阵乘影响，也受到 kernel launch 和访存开销影响，因此选择 RMSNorm 作为优化对象具有合理性。', first_indent=True)
    table(doc, ['热点算子', '现象'], [
        ['aten::linear', 'CUDA total 约 108.943 ms，调用 1773 次'],
        ['aten::matmul', 'CUDA total 约 101.929 ms，调用 1530 次'],
        ['aten::mm', 'self CUDA 约 100.822 ms，调用 1017 次'],
        ['BF16 GEMV/GEMM kernel', 'decode 阶段占据主要 CUDA 时间'],
        ['copy_/mul/to/cat/add', '小算子调用次数多，体现调度和访存开销'],
    ])
    para(doc, 'W8A16 weight-only 量化将权重存储从 26.25 MB 降至 13.1279 MB，接近理论 2 倍压缩。但朴素实现中需要显式反量化，未使用 INT8 Tensor Core fused GEMM，因此速度慢于 FP16 Linear。这说明量化优化必须与底层算子库或自定义 kernel 协同设计。', first_indent=True)
    para(doc, 'CUDA RMSNorm 实验中，fused kernel 相比 two-kernel 取得约 1.604 倍加速，验证了减少中间全局内存访问和 kernel launch 的有效性。', first_indent=True)

    h(doc, '5 总结与展望', 1)
    para(doc, '本实验完成了从框架层到 CUDA 算子层的完整优化流程。框架层基于 PyTorch + Transformers 完成 Qwen2.5-1.5B 的不同精度推理对比；数值层通过 W8A16 weight-only 量化将 INT8 权重与 FP16 激活组合使用；算子层通过 FP16 输入/输出、FP32 累加的 fused RMSNorm kernel 实现底层优化。实验结果体现了结合 GPU 硬件特性、Tensor Core、显存带宽、kernel launch 开销和算子融合策略的软硬协同优化思想。', first_indent=True)
    para(doc, '后续工作包括：将独立 CUDA fused RMSNorm 封装为 PyTorch Extension 或 Triton kernel 并接入 Qwen 端到端推理；使用 cuBLASLt 或 CUTLASS 实现 fused dequant + INT8 GEMM；在更长上下文和更大 batch size 下继续分析 prefill 与 decode 阶段性能变化；在本机普通终端中使用 Nsight Compute 采集 SM throughput、DRAM throughput 和 occupancy 等硬件计数器。', first_indent=True)

    h(doc, '6 参考文献', 1)
    refs = [
        '[1] NVIDIA. CUDA C++ Programming Guide.',
        '[2] NVIDIA. Nsight Compute User Guide.',
        '[3] PyTorch Documentation. CUDA semantics and torch.profiler.',
        '[4] Hugging Face Transformers Documentation.',
        '[5] Qwen Team. Qwen2.5 Technical Report and Model Documentation.',
        '[6] NVIDIA CUTLASS Documentation: CUDA Templates for Linear Algebra Subroutines.',
    ]
    for ref in refs:
        para(doc, ref, first_indent=False)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    try:
        doc.save(OUT)
        final_out = OUT
    except PermissionError:
        final_out = OUT.with_name('《异构计算》实验报告_Qwen2.5_CUDA优化_按模板_修订版.docx')
        doc.save(final_out)
    print(final_out)


if __name__ == '__main__':
    build()
