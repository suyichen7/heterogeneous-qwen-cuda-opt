from __future__ import annotations

import argparse

from common import RESULTS_DIR, cuda_time_ms, ensure_dirs, mean_std, set_seed, write_csv


FIELDS = [
    "matrix_size",
    "fp32_ms",
    "fp16_ms",
    "speedup",
    "max_abs_error",
    "mean_abs_error",
    "relative_error",
    "fp32_memory_mb",
    "fp16_memory_mb",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", nargs="+", type=int, default=[512, 1024, 2048, 4096])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=20)
    args = parser.parse_args()

    import torch

    ensure_dirs()
    set_seed()
    rows = []
    if not torch.cuda.is_available():
        for n in args.sizes:
            rows.append({k: "" for k in FIELDS} | {"matrix_size": n})
        write_csv(RESULTS_DIR / "precision_compare.csv", rows, FIELDS)
        print("CUDA unavailable; wrote empty precision_compare.csv")
        return

    for n in args.sizes:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        a32 = torch.randn((n, n), device="cuda", dtype=torch.float32)
        b32 = torch.randn((n, n), device="cuda", dtype=torch.float32)
        c32 = torch.matmul(a32, b32)
        fp32_mem = torch.cuda.max_memory_allocated() / 1024**2
        fp32_times = cuda_time_ms(lambda: torch.matmul(a32, b32), repeat=args.repeat, warmup=args.warmup)

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        a16 = a32.to(torch.float16)
        b16 = b32.to(torch.float16)
        c16 = torch.matmul(a16, b16).float()
        fp16_mem = torch.cuda.max_memory_allocated() / 1024**2
        fp16_times = cuda_time_ms(lambda: torch.matmul(a16, b16), repeat=args.repeat, warmup=args.warmup)

        diff = (c32 - c16).abs()
        denom = c32.abs().mean().clamp_min(1e-12)
        fp32_ms = mean_std(fp32_times)[0]
        fp16_ms = mean_std(fp16_times)[0]
        rows.append(
            {
                "matrix_size": n,
                "fp32_ms": f"{fp32_ms:.6f}",
                "fp16_ms": f"{fp16_ms:.6f}",
                "speedup": f"{(fp32_ms / fp16_ms):.6f}",
                "max_abs_error": f"{diff.max().item():.8f}",
                "mean_abs_error": f"{diff.mean().item():.8f}",
                "relative_error": f"{(diff.mean() / denom).item():.8f}",
                "fp32_memory_mb": f"{fp32_mem:.2f}",
                "fp16_memory_mb": f"{fp16_mem:.2f}",
            }
        )
        torch.cuda.empty_cache()

    write_csv(RESULTS_DIR / "precision_compare.csv", rows, FIELDS)
    print(RESULTS_DIR / "precision_compare.csv")


if __name__ == "__main__":
    main()

