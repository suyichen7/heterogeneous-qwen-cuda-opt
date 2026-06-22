from __future__ import annotations

import argparse
import math

from common import RESULTS_DIR, cpu_time_ms, cuda_time_ms, ensure_dirs, mean_std, set_seed, torch_dtype, write_csv


FIELDS = [
    "matrix_size",
    "device",
    "dtype",
    "mean_ms",
    "std_ms",
    "min_ms",
    "max_ms",
    "speedup_vs_cpu_fp32",
    "tflops",
    "peak_memory_mb",
    "status",
]


def tflops(n: int, mean_ms: float) -> float:
    if not mean_ms or math.isnan(mean_ms):
        return math.nan
    return 2.0 * n**3 / (mean_ms / 1000.0) / 1e12


def summarize(n: int, device: str, dtype: str, times: list[float], cpu_base: float | None, peak_mb: float, status: str) -> dict:
    mean, std = mean_std(times)
    speedup = cpu_base / mean if cpu_base and mean and not math.isnan(mean) else math.nan
    return {
        "matrix_size": n,
        "device": device,
        "dtype": dtype,
        "mean_ms": f"{mean:.6f}" if not math.isnan(mean) else "",
        "std_ms": f"{std:.6f}" if not math.isnan(std) else "",
        "min_ms": f"{min(times):.6f}" if times else "",
        "max_ms": f"{max(times):.6f}" if times else "",
        "speedup_vs_cpu_fp32": f"{speedup:.6f}" if not math.isnan(speedup) else "",
        "tflops": f"{tflops(n, mean):.6f}" if not math.isnan(mean) else "",
        "peak_memory_mb": f"{peak_mb:.2f}" if peak_mb >= 0 else "",
        "status": status,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", nargs="+", type=int, default=[512, 1024, 2048, 4096])
    parser.add_argument("--include-8192", action="store_true")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--output", default=str(RESULTS_DIR / "matmul_benchmark.csv"))
    args = parser.parse_args()

    import torch

    ensure_dirs()
    set_seed()
    sizes = list(args.sizes)
    if args.include_8192 and 8192 not in sizes:
        sizes.append(8192)

    rows: list[dict] = []
    for n in sizes:
        cpu_base: float | None = None
        try:
            a = torch.randn((n, n), dtype=torch.float32, device="cpu")
            b = torch.randn((n, n), dtype=torch.float32, device="cpu")
            times = cpu_time_ms(lambda: torch.matmul(a, b), repeat=args.repeat, warmup=args.warmup)
            cpu_base = mean_std(times)[0]
            rows.append(summarize(n, "cpu", "fp32", times, cpu_base, 0.0, "ok"))
        except Exception as exc:
            rows.append(summarize(n, "cpu", "fp32", [], None, -1, f"failed: {type(exc).__name__}: {exc}"))

        if not torch.cuda.is_available():
            for dtype in ["fp32", "fp16", "bf16"]:
                rows.append(summarize(n, "cuda", dtype, [], cpu_base, -1, "skipped: cuda unavailable"))
            continue

        for dtype_name in ["fp32", "fp16", "bf16"]:
            if dtype_name == "bf16" and not torch.cuda.is_bf16_supported():
                rows.append(summarize(n, "cuda", dtype_name, [], cpu_base, -1, "skipped: bf16 unsupported"))
                continue
            try:
                dtype = torch_dtype(dtype_name)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                a = torch.randn((n, n), dtype=dtype, device="cuda")
                b = torch.randn((n, n), dtype=dtype, device="cuda")
                times = cuda_time_ms(lambda: torch.matmul(a, b), repeat=args.repeat, warmup=args.warmup)
                peak_mb = torch.cuda.max_memory_allocated() / 1024**2
                rows.append(summarize(n, "cuda", dtype_name, times, cpu_base, peak_mb, "ok"))
            except RuntimeError as exc:
                rows.append(summarize(n, "cuda", dtype_name, [], cpu_base, -1, f"failed: {type(exc).__name__}: {exc}"))
            finally:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    write_csv(RESULTS_DIR / "matmul_benchmark.csv", rows, FIELDS)
    print(RESULTS_DIR / "matmul_benchmark.csv")


if __name__ == "__main__":
    main()

