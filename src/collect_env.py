from __future__ import annotations

import platform
import sys

from common import RESULTS_DIR, ensure_dirs, run_command


def main() -> None:
    ensure_dirs()
    lines: list[str] = []
    lines.append("Experiment: RTX 4060 Ti 16GB heterogeneous computing environment check")
    lines.append(f"Python: {sys.version.replace(chr(10), ' ')}")
    lines.append(f"Executable: {sys.executable}")
    lines.append(f"System: {platform.platform()}")
    lines.append(f"CPU: {platform.processor() or platform.machine()}")

    try:
        import torch

        lines.append(f"PyTorch: {torch.__version__}")
        lines.append(f"torch.version.cuda: {torch.version.cuda}")
        lines.append(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
        lines.append(f"cuDNN version: {torch.backends.cudnn.version()}")
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            lines.append(f"GPU name: {torch.cuda.get_device_name(0)}")
            lines.append(f"CUDA capability: {props.major}.{props.minor}")
            lines.append(f"GPU total memory MB: {props.total_memory / 1024**2:.2f}")
            lines.append(f"CUDA device count: {torch.cuda.device_count()}")
            lines.append(f"BF16 supported: {torch.cuda.is_bf16_supported()}")
    except Exception as exc:
        lines.append(f"PyTorch check failed: {type(exc).__name__}: {exc}")

    try:
        import transformers

        lines.append(f"Transformers: {transformers.__version__}")
    except Exception as exc:
        lines.append(f"Transformers check failed: {type(exc).__name__}: {exc}")

    code, nvcc_out = run_command(["nvcc", "--version"], timeout=20)
    lines.append("")
    lines.append("nvcc --version:")
    lines.append(nvcc_out.strip() if nvcc_out.strip() else f"nvcc unavailable, code={code}")

    code, smi_out = run_command(["nvidia-smi"], timeout=20)
    (RESULTS_DIR / "nvidia_smi.txt").write_text(smi_out, encoding="utf-8")
    lines.append("")
    lines.append("nvidia-smi output saved to results/nvidia_smi.txt")
    lines.append(f"nvidia-smi return code: {code}")

    (RESULTS_DIR / "environment.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(RESULTS_DIR / "environment.txt")
    print(RESULTS_DIR / "nvidia_smi.txt")


if __name__ == "__main__":
    main()

