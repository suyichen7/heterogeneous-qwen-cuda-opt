from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_MODEL = Path(
    r"C:\Users\xyz\.cache\huggingface\hub\models--Qwen--Qwen2.5-1.5B-Instruct\snapshots\989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs"


DTYPES = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
}


PROMPT = "请用三句话解释 CUDA Tensor Core 为什么适合大语言模型推理。"


def cuda_elapsed_ms(fn) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    fn()
    end.record()
    torch.cuda.synchronize()
    return float(start.elapsed_time(end))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--dtype", choices=sorted(DTYPES), default="bf16")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--topk", type=int, default=20)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path), local_files_only=True, trust_remote_code=True)
    messages = [{"role": "user", "content": PROMPT}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to("cuda")

    model = AutoModelForCausalLM.from_pretrained(
        str(args.model_path),
        dtype=DTYPES[args.dtype],
        device_map="cuda",
        attn_implementation="sdpa",
        local_files_only=True,
        trust_remote_code=True,
    ).eval()

    state = {}

    @torch.inference_mode()
    def prefill_once():
        out = model(**inputs, use_cache=True)
        state["past_key_values"] = out.past_key_values
        state["next_token"] = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)

    @torch.inference_mode()
    def decode_steps():
        past_key_values = state["past_key_values"]
        next_token = state["next_token"]
        step_times = []
        for _ in range(args.max_new_tokens):
            def one_step():
                nonlocal past_key_values, next_token
                out = model(input_ids=next_token, past_key_values=past_key_values, use_cache=True)
                past_key_values = out.past_key_values
                next_token = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)

            step_times.append(cuda_elapsed_ms(one_step))
        state["past_key_values"] = past_key_values
        state["next_token"] = next_token
        return step_times

    # Warmup avoids one-time kernel setup dominating the profile.
    prefill_once()
    _ = decode_steps()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    prefill_ms = cuda_elapsed_ms(prefill_once)
    decode_step_times = decode_steps()

    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
        profile_memory=True,
        with_stack=False,
    ) as prof:
        prefill_once()
        _ = decode_steps()

    key_averages = prof.key_averages()
    cuda_table = key_averages.table(
        sort_by="cuda_time_total",
        row_limit=args.topk,
    )

    metrics = {
        "dtype": args.dtype,
        "input_tokens": int(inputs["input_ids"].shape[1]),
        "max_new_tokens": args.max_new_tokens,
        "prefill_ms": prefill_ms,
        "decode_total_ms": sum(decode_step_times),
        "decode_ms_per_step_avg": sum(decode_step_times) / len(decode_step_times),
        "decode_ms_per_step_min": min(decode_step_times),
        "decode_ms_per_step_max": max(decode_step_times),
        "decode_tokens_per_s": args.max_new_tokens / (sum(decode_step_times) / 1000.0),
        "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 4),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = OUTPUT_DIR / f"bottleneck_profile_{args.dtype}.json"
    table_path = OUTPUT_DIR / f"bottleneck_profile_{args.dtype}_cuda_table.txt"
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    table_path.write_text(cuda_table, encoding="utf-8")

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print("\nTop CUDA/ATen operations by CUDA time:")
    print(cuda_table)
    print(f"\nSaved metrics to: {metrics_path}")
    print(f"Saved CUDA table to: {table_path}")


if __name__ == "__main__":
    main()

