from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


DEFAULT_MODEL = Path(
    r"C:\Users\xyz\.cache\huggingface\hub\models--Qwen--Qwen2.5-1.5B-Instruct\snapshots\989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "env_report.json"


def run_version(cmd: list[str], timeout: int = 10) -> str:
    try:
        out = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        text = (out.stdout or out.stderr).strip()
        return text.splitlines()[0] if text else ""
    except Exception as exc:
        return f"ERROR: {exc}"


def command_info(name: str) -> dict:
    path = shutil.which(name)
    info = {"found": bool(path), "path": path}
    if path:
        if name == "nvidia-smi":
            info["version"] = run_version([path])
        elif name == "nvcc":
            info["version"] = run_version([path, "--version"])
        elif name in {"ncu", "nsys"}:
            info["version"] = run_version([path, "--version"])
        elif name in {"cmake", "ninja"}:
            info["version"] = run_version([path, "--version"])
        elif name == "cl":
            info["version"] = run_version([path])
    return info


def module_info(name: str) -> dict:
    found = importlib.util.find_spec(name) is not None
    info = {"found": found}
    if found:
        try:
            module = __import__(name)
            info["version"] = getattr(module, "__version__", "")
        except Exception as exc:
            info["import_error"] = str(exc)
    return info


def main() -> None:
    report: dict = {
        "python": sys.executable,
        "python_version": sys.version,
        "cwd": os.getcwd(),
        "model_path": str(DEFAULT_MODEL),
        "commands": {},
        "python_modules": {},
        "torch_cuda": {},
        "model": {},
        "recommendations": [],
    }

    for name in ["nvidia-smi", "nvcc", "ncu", "nsys", "cl", "cmake", "ninja", "git"]:
        report["commands"][name] = command_info(name)

    for name in ["torch", "transformers", "accelerate", "sentencepiece", "safetensors", "numpy", "psutil"]:
        report["python_modules"][name] = module_info(name)

    if report["python_modules"]["torch"]["found"]:
        import torch

        report["torch_cuda"] = {
            "torch_version": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
        }
        if torch.cuda.is_available():
            report["torch_cuda"].update(
                {
                    "device_name": torch.cuda.get_device_name(0),
                    "capability": torch.cuda.get_device_capability(0),
                    "total_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
                }
            )

    if DEFAULT_MODEL.exists() and report["python_modules"]["transformers"]["found"]:
        try:
            from transformers import AutoConfig, AutoTokenizer

            cfg = AutoConfig.from_pretrained(str(DEFAULT_MODEL), local_files_only=True, trust_remote_code=True)
            tok = AutoTokenizer.from_pretrained(str(DEFAULT_MODEL), local_files_only=True, trust_remote_code=True)
            report["model"] = {
                "exists": True,
                "model_type": getattr(cfg, "model_type", ""),
                "hidden_size": getattr(cfg, "hidden_size", None),
                "num_hidden_layers": getattr(cfg, "num_hidden_layers", None),
                "num_attention_heads": getattr(cfg, "num_attention_heads", None),
                "tokenizer": type(tok).__name__,
                "vocab_size": len(tok),
            }
        except Exception as exc:
            report["model"] = {"exists": True, "load_error": str(exc)}
    else:
        report["model"] = {"exists": DEFAULT_MODEL.exists()}

    if not report["commands"]["nsys"]["found"]:
        report["recommendations"].append("Nsight Systems nsys not found; install it if you need end-to-end timeline profiling.")
    if not report["commands"]["cl"]["found"]:
        report["recommendations"].append("MSVC cl.exe not found; install Visual Studio 2022 Build Tools to compile CUDA extensions on Windows.")
    if not report["python_modules"]["torch"]["found"]:
        report["recommendations"].append("PyTorch is missing in this Python environment; use C:\\Users\\xyz\\.conda\\envs\\astra_internvl\\python.exe.")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nSaved environment report to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

