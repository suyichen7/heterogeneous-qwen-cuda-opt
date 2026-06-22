from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import DATA_DIR, ensure_dirs


CONSTRUCTED_PROMPTS = [
    {
        "id": "cuda_001",
        "category": "cuda",
        "prompt": "用三句话解释 CUDA Tensor Core 为什么适合大语言模型推理。",
    },
    {
        "id": "cuda_002",
        "category": "cuda",
        "prompt": "假设你是 GPU 性能工程师，请分析大语言模型 decode 阶段的主要性能瓶颈。",
    },
    {
        "id": "cuda_003",
        "category": "cuda",
        "prompt": "比较 FP16、BF16 和 INT8 weight-only 量化在 LLM 推理中的优缺点。",
    },
    {
        "id": "cuda_004",
        "category": "cuda",
        "prompt": "解释 RMSNorm 的计算公式，并说明为什么它适合做 CUDA kernel fusion。",
    },
    {
        "id": "llm_001",
        "category": "llm",
        "prompt": "给出一个异构计算课程实验的摘要，主题是 Qwen2.5 模型推理优化。",
    },
    {
        "id": "llm_002",
        "category": "llm",
        "prompt": "请说明长上下文输入会怎样影响 Transformer 推理中的显存占用和吞吐率。",
    },
    {
        "id": "llm_003",
        "category": "llm",
        "prompt": "请把 PyTorch、CUDA Event、Nsight 工具在推理性能分析中的作用整理成一段说明。",
    },
    {
        "id": "reason_001",
        "category": "reasoning",
        "prompt": "一个矩阵乘法实验中，GPU FP16 比 CPU FP32 更快，请从硬件和软件两个层面解释原因。",
    },
    {
        "id": "reason_002",
        "category": "reasoning",
        "prompt": "如果 INT8 量化降低了权重显存但没有提升速度，可能有哪些原因？",
    },
    {
        "id": "summary_001",
        "category": "summary",
        "prompt": "总结以下实验结论：低精度计算可以降低显存占用，底层算子融合可以减少 kernel launch 开销。",
    },
    {
        "id": "summary_002",
        "category": "summary",
        "prompt": "请为一份关于 RTX 4060 Ti 16GB 上 Qwen 推理优化的实验报告写一段结论。",
    },
    {
        "id": "qa_001",
        "category": "qa",
        "prompt": "为什么同一个模型在 FP32、FP16 和 BF16 下可能表现出不同的吞吐率和显存占用？",
    },
]


def repeat_to_length(text: str, target_tokens: int) -> str:
    # The benchmark tokenizer will enforce max_length. Here we only make the source text long enough.
    repeat = max(1, target_tokens // max(len(text) // 2, 1))
    return (text.strip() + "\n") * min(repeat + 2, 96)


def build_rows(lengths: list[int], samples_per_length: int) -> list[dict]:
    rows: list[dict] = []
    for length in lengths:
        for idx in range(samples_per_length):
            item = CONSTRUCTED_PROMPTS[idx % len(CONSTRUCTED_PROMPTS)]
            rows.append(
                {
                    "id": f"{item['id']}_len{length}_{idx + 1:02d}",
                    "source_dataset": "constructed_instruction_benchmark",
                    "category": item["category"],
                    "target_input_tokens": length,
                    "prompt": repeat_to_length(item["prompt"], length),
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lengths", nargs="+", type=int, default=[128, 512, 1024, 2048, 4096])
    parser.add_argument("--samples-per-length", type=int, default=3)
    parser.add_argument("--output", default=str(DATA_DIR / "prompts.jsonl"))
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["constructed"],
        help="Kept for compatibility with run scripts; only the constructed dataset is used.",
    )
    args = parser.parse_args()

    ensure_dirs()
    rows = build_rows(args.lengths, args.samples_per_length)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(output)


if __name__ == "__main__":
    main()
