from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM


DEFAULT_MODEL = Path(
    r"C:\Users\xyz\.cache\huggingface\hub\models--Qwen--Qwen2.5-1.5B-Instruct\snapshots\989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs"


class Int8WeightOnlyLinear(nn.Module):
    def __init__(self, qweight: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor | None):
        super().__init__()
        self.register_buffer("qweight", qweight.contiguous())
        self.register_buffer("scale", scale.contiguous())
        if bias is not None:
            self.register_buffer("bias", bias.contiguous())
        else:
            self.bias = None

    @staticmethod
    def from_linear(linear: nn.Linear) -> "Int8WeightOnlyLinear":
        weight = linear.weight.detach().float()
        scale = weight.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
        qweight = torch.round(weight / scale).clamp(-127, 127).to(torch.int8)
        bias = linear.bias.detach().to(torch.float16) if linear.bias is not None else None
        return Int8WeightOnlyLinear(qweight, scale.to(torch.float16), bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # This dequantizes before matmul for portability. It demonstrates W8A16 memory
        # compression, but real speedups need a fused INT8 Tensor Core GEMM.
        weight = self.qweight.to(dtype=x.dtype) * self.scale.to(dtype=x.dtype)
        return torch.nn.functional.linear(x, weight, self.bias)

    def storage_bytes(self) -> int:
        total = self.qweight.numel() * self.qweight.element_size()
        total += self.scale.numel() * self.scale.element_size()
        if self.bias is not None:
            total += self.bias.numel() * self.bias.element_size()
        return total


def cuda_time_ms(fn, repeat: int = 50) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    for _ in range(repeat):
        fn()
    end.record()
    torch.cuda.synchronize()
    return float(start.elapsed_time(end)) / repeat


def find_first_linear(model: nn.Module, name_hint: str) -> tuple[str, nn.Linear]:
    fallback = None
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            if fallback is None:
                fallback = (name, module)
            if name_hint in name:
                return name, module
    if fallback is None:
        raise RuntimeError("No Linear module found in the model.")
    return fallback


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--name-hint", default="mlp.down_proj")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seq", type=int, default=128)
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "quant_results.csv")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in this Python environment.")

    cfg = AutoConfig.from_pretrained(str(args.model_path), local_files_only=True, trust_remote_code=True)
    print(
        json.dumps(
            {
                "model_type": cfg.model_type,
                "hidden_size": getattr(cfg, "hidden_size", None),
                "intermediate_size": getattr(cfg, "intermediate_size", None),
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    model = AutoModelForCausalLM.from_pretrained(
        str(args.model_path),
        dtype=torch.float16,
        device_map="cuda",
        local_files_only=True,
        trust_remote_code=True,
    ).eval()

    name, linear = find_first_linear(model, args.name_hint)
    linear = linear.to("cuda").eval()
    qlinear = Int8WeightOnlyLinear.from_linear(linear).to("cuda").eval()

    in_features = linear.in_features
    x = torch.randn(args.batch, args.seq, in_features, device="cuda", dtype=torch.float16)

    with torch.inference_mode():
        y_ref = linear(x)
        y_q = qlinear(x)
        max_abs_err = (y_ref - y_q).abs().max().item()
        mean_abs_err = (y_ref - y_q).abs().mean().item()
        ref_ms = cuda_time_ms(lambda: linear(x), args.repeat)
        q_ms = cuda_time_ms(lambda: qlinear(x), args.repeat)

    fp16_weight_bytes = linear.weight.numel() * 2
    if linear.bias is not None:
        fp16_weight_bytes += linear.bias.numel() * 2
    int8_bytes = qlinear.storage_bytes()

    row = {
        "module": name,
        "shape": f"{linear.out_features}x{linear.in_features}",
        "fp16_storage_mb": round(fp16_weight_bytes / 1024**2, 4),
        "int8_storage_mb": round(int8_bytes / 1024**2, 4),
        "compression_ratio": round(fp16_weight_bytes / int8_bytes, 4),
        "max_abs_error": max_abs_err,
        "mean_abs_error": mean_abs_err,
        "fp16_linear_ms": ref_ms,
        "int8_dequant_linear_ms": q_ms,
        "speed_ratio_fp16_over_int8_demo": ref_ms / q_ms,
    }

    print(json.dumps(row, ensure_ascii=False, indent=2))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    exists = args.output.exists()
    with args.output.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)
    print(f"Saved quantization results to: {args.output}")


if __name__ == "__main__":
    main()
