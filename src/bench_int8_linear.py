from __future__ import annotations

import argparse

from common import RESULTS_DIR, cuda_time_ms, ensure_dirs, write_csv


FIELDS = [
    "module",
    "in_features",
    "out_features",
    "batch_tokens",
    "fp16_storage_mb",
    "int8_storage_mb",
    "compression_ratio",
    "fp16_linear_ms",
    "int8_dequant_linear_ms",
    "speed_ratio_fp16_over_int8_demo",
    "max_abs_error",
    "mean_abs_error",
    "status",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-features", type=int, default=8960)
    parser.add_argument("--out-features", type=int, default=1536)
    parser.add_argument("--batch-tokens", type=int, default=16)
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    args = parser.parse_args()

    import torch

    ensure_dirs()
    rows = []
    if not torch.cuda.is_available():
        rows.append({k: "" for k in FIELDS} | {"module": "synthetic_linear", "status": "skipped: cuda unavailable"})
        write_csv(RESULTS_DIR / "int8_linear_benchmark.csv", rows, FIELDS)
        print(RESULTS_DIR / "int8_linear_benchmark.csv")
        return

    x = torch.randn(args.batch_tokens, args.in_features, device="cuda", dtype=torch.float16)
    w_fp16 = torch.randn(args.out_features, args.in_features, device="cuda", dtype=torch.float16)
    scale = w_fp16.abs().amax(dim=1, keepdim=True).float().clamp_min(1e-8) / 127.0
    w_int8 = torch.round(w_fp16.float() / scale).clamp(-127, 127).to(torch.int8)

    def fp16_linear():
        return torch.nn.functional.linear(x, w_fp16)

    def int8_dequant_linear():
        w_deq = (w_int8.float() * scale).to(torch.float16)
        return torch.nn.functional.linear(x, w_deq)

    y_fp16 = fp16_linear()
    y_int8 = int8_dequant_linear()
    fp16_times = cuda_time_ms(fp16_linear, repeat=args.repeat, warmup=args.warmup)
    int8_times = cuda_time_ms(int8_dequant_linear, repeat=args.repeat, warmup=args.warmup)
    fp16_ms = sum(fp16_times) / len(fp16_times)
    int8_ms = sum(int8_times) / len(int8_times)
    fp16_storage = w_fp16.numel() * 2 / 1024**2
    int8_storage = (w_int8.numel() + scale.numel() * 4) / 1024**2
    diff = (y_fp16 - y_int8).abs()

    rows.append(
        {
            "module": "synthetic_qwen_mlp_down_proj_shape",
            "in_features": args.in_features,
            "out_features": args.out_features,
            "batch_tokens": args.batch_tokens,
            "fp16_storage_mb": f"{fp16_storage:.6f}",
            "int8_storage_mb": f"{int8_storage:.6f}",
            "compression_ratio": f"{fp16_storage / int8_storage:.6f}",
            "fp16_linear_ms": f"{fp16_ms:.6f}",
            "int8_dequant_linear_ms": f"{int8_ms:.6f}",
            "speed_ratio_fp16_over_int8_demo": f"{fp16_ms / int8_ms:.6f}",
            "max_abs_error": f"{diff.max().item():.8f}",
            "mean_abs_error": f"{diff.mean().item():.8f}",
            "status": "ok; naive dequant demo, not fused int8 tensor core gemm",
        }
    )
    write_csv(RESULTS_DIR / "int8_linear_benchmark.csv", rows, FIELDS)
    print(RESULTS_DIR / "int8_linear_benchmark.csv")


if __name__ == "__main__":
    main()

