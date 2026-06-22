from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_MODEL = Path(
    r"C:\Users\xyz\.cache\huggingface\hub\models--Qwen--Qwen2.5-1.5B-Instruct\snapshots\989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs"
DEFAULT_PROMPT_FILE = PROJECT_ROOT / "data" / "prompts_open.jsonl"


DTYPES = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


PROMPTS = [
    "Explain why CUDA Tensor Cores are useful for large language model inference.",
    "Summarize an experiment about Qwen2.5 inference optimization.",
    "Analyze the main bottlenecks in the decode stage of LLM inference.",
    "Compare FP16, BF16, and INT8 weight-only quantization for LLM inference.",
]


def load_prompt_records(path: Path, num_samples: int) -> list[dict]:
    if not path.exists():
        return [{"id": f"builtin_{i}", "prompt": prompt} for i, prompt in enumerate(PROMPTS[:num_samples])]
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("prompt"):
                records.append(obj)
            if len(records) >= num_samples:
                break
    if not records:
        raise RuntimeError(f"No prompt records found in {path}")
    return records


def cuda_time_ms(fn) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    fn()
    end.record()
    torch.cuda.synchronize()
    return float(start.elapsed_time(end))


def build_inputs(tokenizer, prompts: list[str], max_input_tokens: int):
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    texts = []
    for prompt in prompts:
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        texts.append(text)

    return tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_input_tokens,
    )


@torch.inference_mode()
def run_prefill_decode(model, inputs, max_new_tokens: int) -> dict:
    input_ids = inputs["input_ids"].to(model.device)
    attention_mask = inputs.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(model.device)

    state = {}

    def prefill():
        out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
        state["past_key_values"] = out.past_key_values
        state["next_token"] = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)

    prefill_ms = cuda_time_ms(prefill)

    decode_times = []
    generated = []
    past_key_values = state["past_key_values"]
    next_token = state["next_token"]

    for _ in range(max_new_tokens):
        def decode_step():
            nonlocal past_key_values, next_token
            out = model(input_ids=next_token, past_key_values=past_key_values, use_cache=True)
            past_key_values = out.past_key_values
            next_token = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)

        decode_times.append(cuda_time_ms(decode_step))
        generated.append(next_token.detach().cpu())

    total_decode_ms = sum(decode_times)
    batch = input_ids.shape[0]
    total_generated_tokens = batch * max_new_tokens
    tokens_per_s = total_generated_tokens / max(total_decode_ms / 1000.0, 1e-9)

    return {
        "input_tokens": int(input_ids.shape[1]),
        "batch_size": int(batch),
        "max_new_tokens": int(max_new_tokens),
        "prefill_ms": prefill_ms,
        "decode_total_ms": total_decode_ms,
        "decode_ms_per_token_step": total_decode_ms / max(max_new_tokens, 1),
        "tokens_per_s": tokens_per_s,
    }


def load_model(model_path: Path, dtype_name: str, attn_impl: str):
    dtype = DTYPES[dtype_name]
    kwargs = {
        "dtype": dtype,
        "device_map": "cuda",
        "local_files_only": True,
        "trust_remote_code": True,
    }
    if attn_impl != "auto":
        kwargs["attn_implementation"] = attn_impl
    return AutoModelForCausalLM.from_pretrained(str(model_path), **kwargs)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--dtype", choices=sorted(DTYPES), default="fp16")
    parser.add_argument("--attn-impl", choices=["auto", "eager", "sdpa"], default="sdpa")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--prompt-file", type=Path, default=DEFAULT_PROMPT_FILE)
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--max-input-tokens", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "inference_results.csv")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in this Python environment.")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path), local_files_only=True, trust_remote_code=True)
    model = load_model(args.model_path, args.dtype, args.attn_impl)
    model.eval()

    prompt_records = load_prompt_records(args.prompt_file, args.num_samples)
    prompt_batches = [
        prompt_records[i : i + args.batch_size] for i in range(0, len(prompt_records), args.batch_size)
    ]

    warmup_prompts = [rec["prompt"] for rec in prompt_batches[0]]
    warmup_inputs = build_inputs(tokenizer, warmup_prompts, args.max_input_tokens)
    for _ in range(args.warmup):
        _ = run_prefill_decode(model, warmup_inputs, min(args.max_new_tokens, 8))

    rows = []
    for i in range(args.repeat):
        for batch_id, batch_records in enumerate(prompt_batches):
            prompts = [rec["prompt"] for rec in batch_records]
            sample_ids = ",".join(str(rec.get("id", batch_id)) for rec in batch_records)
            inputs = build_inputs(tokenizer, prompts, args.max_input_tokens)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            metrics = run_prefill_decode(model, inputs, args.max_new_tokens)
            wall_s = time.perf_counter() - t0
            metrics.update(
                {
                    "repeat_id": i,
                    "batch_id": batch_id,
                    "sample_ids": sample_ids,
                    "dataset": str(args.prompt_file),
                    "dtype": args.dtype,
                    "attn_impl": args.attn_impl,
                    "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 4),
                    "wall_s": wall_s,
                    "model_path": str(args.model_path),
                }
            )
            rows.append(metrics)
            print(json.dumps(metrics, ensure_ascii=False, indent=2))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    exists = args.output.exists()
    with args.output.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if not exists:
            writer.writeheader()
        writer.writerows(rows)

    avg_tps = sum(row["tokens_per_s"] for row in rows) / len(rows)
    avg_decode = sum(row["decode_ms_per_token_step"] for row in rows) / len(rows)
    print(f"\nAverage decode tokens/s: {avg_tps:.2f}")
    print(f"Average decode ms/token step: {avg_decode:.3f}")
    print(f"Saved results to: {args.output}")


if __name__ == "__main__":
    main()
