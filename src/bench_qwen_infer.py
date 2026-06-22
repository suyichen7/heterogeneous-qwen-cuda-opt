from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from common import DATA_DIR, RESULTS_DIR, cuda_time_ms, ensure_dirs, get_default_model_path, torch_dtype, write_csv


FIELDS = [
    "input_length",
    "dtype",
    "source_dataset",
    "sample_id",
    "actual_input_tokens",
    "ttft_ms",
    "tpot_ms",
    "tokens_per_s",
    "peak_memory_mb",
    "generated_text_preview",
    "status",
]


def load_records(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def build_inputs(tokenizer, prompt: str, max_input_tokens: int):
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tokenizer(text, return_tensors="pt", truncation=True, max_length=max_input_tokens)


def run_one(model, tokenizer, prompt: str, max_input_tokens: int, max_new_tokens: int) -> dict:
    import torch

    inputs = build_inputs(tokenizer, prompt, max_input_tokens)
    input_ids = inputs["input_ids"].to(model.device)
    attention_mask = inputs.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(model.device)

    state = {}

    def prefill():
        out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
        state["past_key_values"] = out.past_key_values
        state["next_token"] = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)

    prefill_ms = cuda_time_ms(prefill, repeat=1, warmup=0)[0]
    generated = [state["next_token"].detach().cpu()]
    past_key_values = state["past_key_values"]
    next_token = state["next_token"]
    decode_times = []

    for step in range(max_new_tokens):
        def decode_step():
            nonlocal past_key_values, next_token
            out = model(input_ids=next_token, past_key_values=past_key_values, use_cache=True)
            past_key_values = out.past_key_values
            next_token = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)

        ms = cuda_time_ms(decode_step, repeat=1, warmup=0)[0]
        decode_times.append(ms)
        if step + 1 < max_new_tokens:
            generated.append(next_token.detach().cpu())

    ttft_ms = prefill_ms + (decode_times[0] if decode_times else 0.0)
    tpot_ms = sum(decode_times[1:]) / max(len(decode_times) - 1, 1) if len(decode_times) > 1 else 0.0
    tokens_per_s = max_new_tokens / max(sum(decode_times) / 1000.0, 1e-9)
    gen_ids = torch.cat(generated, dim=1)
    preview = tokenizer.decode(gen_ids[0], skip_special_tokens=True)[:80]
    return {
        "actual_input_tokens": int(input_ids.shape[1]),
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "tokens_per_s": tokens_per_s,
        "generated_text_preview": preview,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, default=get_default_model_path())
    parser.add_argument("--prompt-file", type=Path, default=DATA_DIR / "prompts.jsonl")
    parser.add_argument("--lengths", nargs="+", type=int, default=[128, 512, 1024, 2048, 4096])
    parser.add_argument("--dtypes", nargs="+", default=["fp32", "fp16", "bf16"])
    parser.add_argument("--num-samples", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--attn-impl", choices=["auto", "eager", "sdpa"], default="sdpa")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ensure_dirs()
    rows: list[dict] = []
    if not torch.cuda.is_available():
        write_csv(RESULTS_DIR / "qwen_infer_benchmark.csv", rows, FIELDS)
        print("CUDA unavailable; wrote empty qwen_infer_benchmark.csv")
        return
    if not args.prompt_file.exists():
        raise FileNotFoundError(f"Missing prompt file: {args.prompt_file}. Run prepare_data.py first.")

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path), local_files_only=True, trust_remote_code=True)
    records = load_records(args.prompt_file)

    for dtype_name in args.dtypes:
        if dtype_name == "bf16" and not torch.cuda.is_bf16_supported():
            for length in args.lengths:
                rows.append({k: "" for k in FIELDS} | {"input_length": length, "dtype": dtype_name, "status": "skipped: bf16 unsupported"})
            continue
        model = None
        try:
            kwargs = {
                "dtype": torch_dtype(dtype_name),
                "device_map": "cuda",
                "local_files_only": True,
                "trust_remote_code": True,
            }
            if args.attn_impl != "auto":
                kwargs["attn_implementation"] = args.attn_impl
            model = AutoModelForCausalLM.from_pretrained(str(args.model_path), **kwargs)
            model.eval()

            for length in args.lengths:
                candidates = [r for r in records if int(r.get("target_input_tokens", length)) == length]
                if not candidates:
                    candidates = records
                selected = []
                by_dataset: dict[str, list[dict]] = {}
                for rec in candidates:
                    by_dataset.setdefault(rec.get("source_dataset", "unknown"), []).append(rec)
                for dataset_name in sorted(by_dataset):
                    selected.extend(by_dataset[dataset_name][: args.num_samples])
                for rec in selected:
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    try:
                        metrics = run_one(model, tokenizer, rec["prompt"], length, args.max_new_tokens)
                        rows.append(
                            {
                                "input_length": length,
                                "dtype": dtype_name,
                                "source_dataset": rec.get("source_dataset", ""),
                                "sample_id": rec.get("id", ""),
                                "actual_input_tokens": metrics["actual_input_tokens"],
                                "ttft_ms": f"{metrics['ttft_ms']:.6f}",
                                "tpot_ms": f"{metrics['tpot_ms']:.6f}",
                                "tokens_per_s": f"{metrics['tokens_per_s']:.6f}",
                                "peak_memory_mb": f"{torch.cuda.max_memory_allocated() / 1024**2:.2f}",
                                "generated_text_preview": metrics["generated_text_preview"],
                                "status": "ok",
                            }
                        )
                    except RuntimeError as exc:
                        rows.append(
                            {k: "" for k in FIELDS}
                            | {
                                "input_length": length,
                                "dtype": dtype_name,
                                "source_dataset": rec.get("source_dataset", ""),
                                "sample_id": rec.get("id", ""),
                                "status": f"failed: {type(exc).__name__}: {exc}",
                            }
                        )
        finally:
            del model
            torch.cuda.empty_cache()

    write_csv(RESULTS_DIR / "qwen_infer_benchmark.csv", rows, FIELDS)
    print(RESULTS_DIR / "qwen_infer_benchmark.csv")


if __name__ == "__main__":
    main()
