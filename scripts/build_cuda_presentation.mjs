import fs from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";

const ROOT = "C:/Users/xyz/Documents/New project/llm_cuda_optimization";
const OUT_DIR = path.join(ROOT, "outputs", "ppt_qwen_cuda");
const PREVIEW_DIR = path.join(OUT_DIR, "preview");
const TEMPLATE = path.join(ROOT, "outputs", "template_ascii.pptx");
const FINAL = path.join(ROOT, "outputs", "qwen25_cuda_optimization_5min_presentation.pptx");
const SKILL_DIR = "C:/Users/xyz/.codex/plugins/cache/openai-primary-runtime/presentations/26.614.11602/skills/presentations";

const { importArtifactTool, ensureArtifactToolWorkspace } = await import(
  pathToFileURL(path.join(SKILL_DIR, "scripts", "artifact_tool_utils.mjs")).href
);

async function writeBlob(filePath, blob) {
  await fs.writeFile(filePath, new Uint8Array(await blob.arrayBuffer()));
}

function addText(slide, text, x, y, w, h, {
  size = 24,
  color = "#1F2933",
  bold = false,
  font = "Microsoft YaHei",
  align = "left",
  fill = "none",
  line = "none",
} = {}) {
  const shape = slide.shapes.add({
    geometry: "textbox",
    position: { left: x, top: y, width: w, height: h },
    fill,
    line: { style: "solid", fill: line, width: line === "none" ? 0 : 1 },
  });
  shape.text = text;
  shape.text.style = { fontSize: size, color, bold, fontFace: font, alignment: align };
  return shape;
}

function addBox(slide, text, x, y, w, h, {
  size = 20,
  color = "#0F172A",
  fill = "#FFFFFF",
  line = "#D7E3EA",
  bold = false,
  radius = "rounded-lg",
} = {}) {
  const shape = slide.shapes.add({
    geometry: "roundRect",
    position: { left: x, top: y, width: w, height: h },
    fill,
    line: { style: "solid", fill: line, width: 1 },
    borderRadius: radius,
  });
  shape.text = text;
  shape.text.style = { fontSize: size, color, bold, fontFace: "Microsoft YaHei", alignment: "center" };
  return shape;
}

function addKpi(slide, value, label, x, y, w, h, accent = "#0798B7") {
  const box = slide.shapes.add({
    geometry: "roundRect",
    position: { left: x, top: y, width: w, height: h },
    fill: "#F4FBFD",
    line: { style: "solid", fill: "#B9E1EA", width: 1 },
    borderRadius: "rounded-lg",
  });
  addText(slide, value, x + 10, y + 16, w - 20, 48, { size: 33, color: accent, bold: true, align: "center" });
  addText(slide, label, x + 10, y + 68, w - 20, 40, { size: 15, color: "#31505A", align: "center" });
  return box;
}

function addBar(slide, label, value, maxValue, x, y, w, color) {
  addText(slide, label, x, y - 2, 135, 24, { size: 16, color: "#1F2933" });
  slide.shapes.add({
    geometry: "rect",
    position: { left: x + 145, top: y, width: w, height: 18 },
    fill: "#E5EEF2",
    line: { style: "solid", fill: "none", width: 0 },
  });
  slide.shapes.add({
    geometry: "rect",
    position: { left: x + 145, top: y, width: Math.round(w * value / maxValue), height: 18 },
    fill: color,
    line: { style: "solid", fill: "none", width: 0 },
  });
  addText(slide, String(value), x + 155 + w, y - 3, 72, 24, { size: 15, color: "#334155" });
}

function addArrow(slide, x, y, w) {
  slide.shapes.add({
    geometry: "rightArrow",
    position: { left: x, top: y, width: w, height: 28 },
    fill: "#0798B7",
    line: { style: "solid", fill: "none", width: 0 },
  });
}

function addFooter(slide, n) {
  addText(slide, String(n).padStart(2, "0"), 1110, 686, 50, 22, {
    size: 13,
    color: "#FFFFFF",
    bold: true,
    align: "right",
  });
}

await fs.mkdir(PREVIEW_DIR, { recursive: true });
await fs.writeFile(path.join(OUT_DIR, "source-notes.txt"), [
  "Source: user-provided Word report 《异构计算》实验报告.docx.",
  "Source: user-provided BJUT PowerPoint template 模板.pptx.",
  "Metrics used: FP32/FP16/BF16 inference, W8A16 quantization, PyTorch Profiler hotspots, standalone CUDA RMSNorm benchmark.",
  "Deck target: about 5 minutes, 7 slides.",
].join("\n"), "utf8");
await fs.writeFile(path.join(OUT_DIR, "slide-plan.txt"), [
  "1. Cover: topic and presenter.",
  "2. Contents: 5-minute storyline.",
  "3. Experiment route: framework to kernel optimization.",
  "4. System setup and workflow.",
  "5. Precision and quantization results.",
  "6. Bottleneck localization and RMSNorm CUDA optimization.",
  "7. Summary and next steps.",
].join("\n"), "utf8");

const workspace = path.join(process.env.TEMP || "C:/Users/xyz/AppData/Local/Temp", "codex-presentations", "manual-qwen-cuda-ppt", "tmp");
await fs.mkdir(workspace, { recursive: true });
await ensureArtifactToolWorkspace(workspace);
const { FileBlob, PresentationFile } = await importArtifactTool(workspace);

const presentation = await PresentationFile.importPptx(await FileBlob.load(TEMPLATE));
const slides = presentation.slides.items;

// Slide 1: cover
addText(slides[0], "基于 NVIDIA CUDA 的\nQwen2.5-1.5B 推理软硬协同优化", 140, 202, 1000, 96, {
  size: 38,
  bold: true,
  color: "#07596B",
  align: "center",
});
addText(slides[0], "异构计算课程实验汇报 · 约 5 分钟", 315, 316, 650, 32, {
  size: 22,
  color: "#334155",
  align: "center",
});
addText(slides[0], "相一卓  S202588054  ·  RTX 4060 Ti 16GB  ·  Qwen2.5-1.5B-Instruct", 245, 356, 790, 30, {
  size: 17,
  color: "#475569",
  align: "center",
});

// Slide 2: contents
addText(slides[1], "汇报主线", 430, 96, 260, 45, { size: 34, bold: true, color: "#07596B" });
[
  ["01", "实验目标与软硬协同设计"],
  ["02", "本地 RTX 4060 Ti 上的推理基线"],
  ["03", "W8A16 混合精度量化实验"],
  ["04", "Profiler 定位 decode 阶段瓶颈"],
  ["05", "CUDA fused RMSNorm 算子优化与结论"],
].forEach(([idx, text], i) => {
  const y = 175 + i * 76;
  addText(slides[1], idx, 430, y, 58, 34, { size: 25, bold: true, color: "#0798B7" });
  addText(slides[1], text, 500, y + 2, 610, 34, { size: 24, color: "#1F2933" });
});
addFooter(slides[1], 2);

// Slide 3: section / route
addText(slides[2], "实验路线：从框架推理到 CUDA 算子优化", 95, 306, 1090, 56, {
  size: 33,
  bold: true,
  color: "#07596B",
  align: "center",
});
addText(slides[2], "基线测量 → 量化压缩 → 瓶颈定位 → kernel fusion → 效果验证", 145, 378, 990, 34, {
  size: 24,
  color: "#FFFFFF",
  bold: true,
  align: "center",
});
addText(slides[2], "目标：不只比较应用层推理速度，而是把模型结构、CUDA 工具和底层算子实现联系起来", 185, 436, 910, 36, {
  size: 20,
  color: "#EAF7FA",
  align: "center",
});
addFooter(slides[2], 3);

// Slide 4: system design and workflow
addText(slides[3], "系统实验设计", 84, 28, 620, 42, { size: 30, bold: true, color: "#07596B" });
const boxes = [
  ["框架层", "PyTorch + Transformers\n本地加载 Qwen2.5-1.5B"],
  ["数值层", "FP32 / FP16 / BF16\nW8A16 weight-only"],
  ["分析层", "CUDA Event\nPyTorch Profiler"],
  ["算子层", "CUDA C++\nRMSNorm fused kernel"],
];
boxes.forEach(([title, body], i) => {
  const x = 92 + i * 285;
  addBox(slides[3], title, x, 145, 210, 54, { size: 22, bold: true, fill: "#0798B7", color: "#FFFFFF", line: "#0798B7" });
  addBox(slides[3], body, x, 210, 210, 118, { size: 18, fill: "#F7FBFD", line: "#B9E1EA" });
  if (i < boxes.length - 1) addArrow(slides[3], x + 218, 251, 54);
});
addText(slides[3], "硬件平台：NVIDIA GeForce RTX 4060 Ti 16GB；CUDA Toolkit 12.6；Windows 11", 116, 390, 1040, 30, { size: 20, color: "#334155" });
addText(slides[3], "实验数据：16 条固定 prompt，batch size=2，输出 16 tokens；指标覆盖 prefill、decode、tokens/s、显存和误差", 116, 430, 1040, 54, { size: 20, color: "#334155" });
addText(slides[3], "设计思想：先测端到端现象，再定位瓶颈，最后用 CUDA kernel 验证可落地的底层优化方向。", 116, 505, 1040, 34, { size: 21, bold: true, color: "#07596B" });
addFooter(slides[3], 4);

// Slide 5: results
addText(slides[4], "不同精度与 W8A16 量化结果", 76, 50, 710, 44, { size: 30, bold: true, color: "#07596B" });
addKpi(slides[4], "1.309×", "FP16 decode 吞吐提升", 78, 130, 220, 125);
addKpi(slides[4], "1.314×", "BF16 decode 吞吐提升", 325, 130, 220, 125);
addKpi(slides[4], "≈50%", "FP16/BF16 显存降低", 572, 130, 220, 125);
addKpi(slides[4], "1.9996×", "INT8 权重存储压缩", 819, 130, 240, 125);
addText(slides[4], "Decode 吞吐 tokens/s", 82, 302, 320, 30, { size: 22, bold: true, color: "#1F2933" });
addBar(slides[4], "FP32", 59.37, 80, 88, 352, 300, "#94A3B8");
addBar(slides[4], "FP16", 77.72, 80, 88, 392, 300, "#0798B7");
addBar(slides[4], "BF16", 78.05, 80, 88, 432, 300, "#0E7490");
addText(slides[4], "量化观察", 675, 306, 210, 30, { size: 22, bold: true, color: "#1F2933" });
addText(slides[4], "• down_proj 层：1536 × 8960\n• FP16 权重：26.25 MB\n• INT8 weight-only：13.1279 MB\n• mean abs error：0.0204\n• 朴素显式反量化未获得速度收益", 675, 346, 330, 145, { size: 17, color: "#334155" });
addText(slides[4], "结论：低精度推理降低显存并提升吞吐；量化要想加速，需要 fused dequant + INT8 GEMM 等底层库/算子配合。", 82, 535, 1000, 50, { size: 20, bold: true, color: "#07596B" });
addFooter(slides[4], 5);

// Slide 6: bottleneck + RMSNorm optimization
addText(slides[5], "瓶颈定位与 CUDA RMSNorm 优化", 76, 50, 720, 44, { size: 30, bold: true, color: "#07596B" });
addBox(slides[5], "Profiler 发现", 78, 124, 250, 54, { size: 22, bold: true, fill: "#0798B7", color: "#FFFFFF", line: "#0798B7" });
addText(slides[5], "热点集中在 aten::linear、aten::matmul、aten::mm 和 BF16 GEMV/GEMM；同时 copy_、mul、to、cat、add 等小算子调用频繁。", 80, 196, 470, 112, { size: 20, color: "#334155" });
addBox(slides[5], "优化判断", 78, 337, 250, 54, { size: 22, bold: true, fill: "#07596B", color: "#FFFFFF", line: "#07596B" });
addText(slides[5], "大型 GEMM 交给 cuBLAS/Tensor Core；高频轻量算子更适合 kernel fusion，减少 launch 和中间全局内存访问。", 80, 408, 470, 112, { size: 20, color: "#334155" });
addArrow(slides[5], 565, 314, 80);
addBox(slides[5], "Two-kernel RMSNorm", 682, 140, 260, 70, { size: 20, bold: true, fill: "#F7FBFD", line: "#B9E1EA" });
addText(slides[5], "计算 rms → 写中间结果\n第二个 kernel 完成归一化", 700, 224, 310, 56, { size: 17, color: "#334155" });
addBox(slides[5], "Fused RMSNorm", 682, 330, 260, 70, { size: 20, bold: true, fill: "#E6F7FB", line: "#0798B7" });
addText(slides[5], "单个 kernel 内完成归约、rsqrt、乘权重和写回", 700, 414, 320, 56, { size: 17, color: "#334155" });
addKpi(slides[5], "1.604×", "fused 相比 two-kernel 加速", 990, 190, 190, 118);
addKpi(slides[5], "0", "max abs error", 990, 355, 190, 118);
addText(slides[5], "关键逻辑：端到端 profiling 暴露小算子与访存/调度开销，RMSNorm 作为高频归一化算子，可用融合验证底层优化收益。", 78, 548, 1080, 44, { size: 20, bold: true, color: "#07596B" });
addFooter(slides[5], 6);

// Slide 7: thanks + summary
slides[6].shapes.add({
  geometry: "rect",
  position: { left: 485, top: 250, width: 340, height: 110 },
  fill: "#0798B7",
  line: { style: "solid", fill: "none", width: 0 },
});
addText(slides[6], "总结", 150, 176, 220, 44, { size: 34, bold: true, color: "#FFFFFF" });
addText(slides[6], "• 完成 PyTorch + CUDA 的本地 Qwen 推理实验\n• FP16/BF16 降低显存并提升 decode 吞吐\n• W8A16 验证 INT8 权重与 FP16 激活压缩效果\n• Profiler 定位瓶颈，fused RMSNorm 获得 1.604× 单算子加速", 150, 238, 760, 158, {
  size: 21,
  color: "#FFFFFF",
});
addText(slides[6], "谢谢！", 528, 465, 240, 60, { size: 44, color: "#FFFFFF", bold: true, align: "center" });

for (const [index, slide] of slides.entries()) {
  const stem = `slide-${String(index + 1).padStart(2, "0")}`;
  const png = await presentation.export({ slide, format: "png", scale: 1 });
  await writeBlob(path.join(PREVIEW_DIR, `${stem}.png`), png);
  const layout = await slide.export({ format: "layout" });
  await fs.writeFile(path.join(PREVIEW_DIR, `${stem}.layout.json`), await layout.text(), "utf8");
}
const montage = await presentation.export({ format: "webp", montage: true, scale: 1 });
await writeBlob(path.join(PREVIEW_DIR, "deck-montage.webp"), montage);

const pptx = await PresentationFile.exportPptx(presentation);
await pptx.save(FINAL);
console.log(FINAL);
