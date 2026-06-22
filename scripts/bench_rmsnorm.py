from __future__ import annotations

import argparse
import csv
import json
import os
import traceback
from pathlib import Path

import torch
import torch.utils.cpp_extension as cpp_extension


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXT_DIR = PROJECT_ROOT / "cuda_ext"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


DTYPES = {
    "fp32": torch.float32,
    "fp16": torch.float16,
}


def torch_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    var = x.float().pow(2).mean(dim=-1, keepdim=True)
    y = x.float() * torch.rsqrt(var + eps)
    return (y.to(dtype=x.dtype) * weight).to(dtype=x.dtype)


def cuda_time_ms(fn, repeat: int) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    for _ in range(repeat):
        fn()
    end.record()
    torch.cuda.synchronize()
    return float(start.elapsed_time(end)) / repeat


def load_extension():
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")
    if os.name == "nt":
        cpp_extension.SUBPROCESS_DECODE_ARGS = ("utf-8", "replace")
        vs_ninja = Path(
            r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja"
        )
        msvc_root = Path(
            r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC"
        )
        msvc_bins = sorted(msvc_root.glob(r"*\bin\Hostx64\x64"), reverse=True)
        path_parts = []
        if (vs_ninja / "ninja.exe").exists():
            path_parts.append(str(vs_ninja))
        if msvc_bins and (msvc_bins[0] / "cl.exe").exists():
            path_parts.append(str(msvc_bins[0]))
        if path_parts:
            os.environ["PATH"] = os.pathsep.join(path_parts + [os.environ.get("PATH", "")])
        os.environ["CC"] = "cl"
        os.environ["CXX"] = "cl"
    ext_name = "rmsnorm_cuda_ext_v5"
    build_dir = OUTPUT_DIR / "torch_extensions" / ext_name
    build_dir.mkdir(parents=True, exist_ok=True)
    return cpp_extension.load(
        name=ext_name,
        sources=[str(EXT_DIR / "rmsnorm.cpp"), str(EXT_DIR / "rmsnorm_kernel.cu")],
        build_directory=str(build_dir),
        extra_cflags=["/O2"] if os.name == "nt" else ["-O3"],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        verbose=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=512)
    parser.add_argument("--hidden", type=int, default=1536)
    parser.add_argument("--dtype", choices=sorted(DTYPES), default="fp16")
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeat", type=int, default=200)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "rmsnorm_results.csv")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in this Python environment.")

    dtype = DTYPES[args.dtype]
    x = torch.randn(args.rows, args.hidden, device="cuda", dtype=dtype)
    weight = torch.randn(args.hidden, device="cuda", dtype=dtype)

    ext = None
    build_error = None
    try:
        ext = load_extension()
    except Exception as exc:
        build_error = f"{exc}\n{traceback.format_exc()}"

    with torch.inference_mode():
        for _ in range(args.warmup):
            _ = torch_rmsnorm(x, weight, args.eps)
            if ext is not None:
                _ = ext.forward(x, weight, args.eps)

        torch_ms = cuda_time_ms(lambda: torch_rmsnorm(x, weight, args.eps), args.repeat)

        row = {
            "rows": args.rows,
            "hidden": args.hidden,
            "dtype": args.dtype,
            "torch_rmsnorm_ms": torch_ms,
            "custom_rmsnorm_ms": None,
            "speedup": None,
            "max_abs_error": None,
            "build_error": build_error,
        }

        if ext is not None:
            y_ref = torch_rmsnorm(x, weight, args.eps)
            y_ext = ext.forward(x, weight, args.eps)
            custom_ms = cuda_time_ms(lambda: ext.forward(x, weight, args.eps), args.repeat)
            row.update(
                {
                    "custom_rmsnorm_ms": custom_ms,
                    "speedup": torch_ms / custom_ms,
                    "max_abs_error": (y_ref - y_ext).abs().max().item(),
                    "build_error": "",
                }
            )

    print(json.dumps(row, ensure_ascii=False, indent=2))
    if build_error:
        print("\nCUDA extension build failed. Check MSVC, CUDA, and Windows code page settings in the build log above.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    exists = args.output.exists()
    with args.output.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)
    print(f"Saved RMSNorm results to: {args.output}")


if __name__ == "__main__":
    main()
