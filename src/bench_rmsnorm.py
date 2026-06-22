from __future__ import annotations

import argparse
import re
from pathlib import Path

from common import PROJECT_ROOT, RESULTS_DIR, cuda_time_ms, ensure_dirs, write_csv


FIELDS = [
    "implementation",
    "rows",
    "hidden",
    "mean_ms",
    "bandwidth_gb_s",
    "speedup_vs_two_kernel",
    "max_abs_error",
    "source",
    "status",
]


def try_standalone_exe() -> list[dict] | None:
    exe = PROJECT_ROOT / "outputs" / "standalone" / "standalone_rmsnorm.exe"
    if not exe.exists():
        return None
    from common import run_command

    code, out = run_command([str(exe)], timeout=60)
    if code != 0:
        return None
    rows = 512
    hidden = 1536
    repeat = re.search(r"Rows:\s*(\d+),\s*Hidden:\s*(\d+)", out)
    if repeat:
        rows = int(repeat.group(1))
        hidden = int(repeat.group(2))
    two = re.search(r"Two-kernel RMSNorm:\s*([0-9.]+)\s*ms,\s*approx\s*([0-9.]+)\s*GB/s", out)
    fused = re.search(r"Fused RMSNorm:\s*([0-9.]+)\s*ms,\s*approx\s*([0-9.]+)\s*GB/s", out)
    speed = re.search(r"Speedup:\s*([0-9.]+)x", out)
    err = re.search(r"Max abs error:\s*([0-9.]+)", out)
    if not (two and fused):
        return None
    speedup = float(speed.group(1)) if speed else float(two.group(1)) / float(fused.group(1))
    max_err = float(err.group(1)) if err else 0.0
    return [
        {
            "implementation": "two_kernel_rmsnorm",
            "rows": rows,
            "hidden": hidden,
            "mean_ms": two.group(1),
            "bandwidth_gb_s": two.group(2),
            "speedup_vs_two_kernel": "1.000000",
            "max_abs_error": "",
            "source": "standalone_cuda_exe",
            "status": "ok",
        },
        {
            "implementation": "fused_rmsnorm",
            "rows": rows,
            "hidden": hidden,
            "mean_ms": fused.group(1),
            "bandwidth_gb_s": fused.group(2),
            "speedup_vs_two_kernel": f"{speedup:.6f}",
            "max_abs_error": f"{max_err:.8f}",
            "source": "standalone_cuda_exe",
            "status": "ok",
        },
    ]


def torch_fallback(rows: int, hidden: int, repeat: int, warmup: int) -> list[dict]:
    import torch

    if not torch.cuda.is_available():
        return [
            {k: "" for k in FIELDS}
            | {"implementation": "two_kernel_rmsnorm", "rows": rows, "hidden": hidden, "source": "torch_fallback", "status": "skipped: cuda unavailable"}
        ]
    x = torch.randn(rows, hidden, device="cuda", dtype=torch.float16)
    w = torch.randn(hidden, device="cuda", dtype=torch.float16)
    eps = 1e-6

    def two_kernel_like():
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps)
        return (x * rms.to(x.dtype)) * w

    def fused_like():
        return torch.nn.functional.rms_norm(x, (hidden,), w, eps=eps)

    y_ref = two_kernel_like()
    y = fused_like()
    two_times = cuda_time_ms(two_kernel_like, repeat=repeat, warmup=warmup)
    fused_times = cuda_time_ms(fused_like, repeat=repeat, warmup=warmup)
    two_ms = sum(two_times) / len(two_times)
    fused_ms = sum(fused_times) / len(fused_times)
    bytes_two = rows * hidden * 2 * 4 / 1e9
    bytes_fused = rows * hidden * 2 * 2 / 1e9
    return [
        {
            "implementation": "two_kernel_like_torch",
            "rows": rows,
            "hidden": hidden,
            "mean_ms": f"{two_ms:.6f}",
            "bandwidth_gb_s": f"{bytes_two / (two_ms / 1000.0):.6f}",
            "speedup_vs_two_kernel": "1.000000",
            "max_abs_error": "",
            "source": "torch_fallback",
            "status": "ok",
        },
        {
            "implementation": "fused_rmsnorm_torch",
            "rows": rows,
            "hidden": hidden,
            "mean_ms": f"{fused_ms:.6f}",
            "bandwidth_gb_s": f"{bytes_fused / (fused_ms / 1000.0):.6f}",
            "speedup_vs_two_kernel": f"{two_ms / fused_ms:.6f}",
            "max_abs_error": f"{(y_ref - y).abs().max().item():.8f}",
            "source": "torch_fallback",
            "status": "ok",
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=512)
    parser.add_argument("--hidden", type=int, default=1536)
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--prefer-standalone", action="store_true")
    args = parser.parse_args()

    ensure_dirs()
    rows = try_standalone_exe() if args.prefer_standalone else None
    if rows is None:
        rows = torch_fallback(args.rows, args.hidden, args.repeat, args.warmup)
    write_csv(RESULTS_DIR / "rmsnorm_benchmark.csv", rows, FIELDS)
    print(RESULTS_DIR / "rmsnorm_benchmark.csv")


if __name__ == "__main__":
    main()

