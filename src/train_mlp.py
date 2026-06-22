from __future__ import annotations

import argparse
from contextlib import nullcontext
import time

from common import RESULTS_DIR, ensure_dirs, set_seed, write_csv


FIELDS = ["mode", "epoch", "loss", "accuracy", "epoch_time_ms", "samples_per_s", "peak_memory_mb", "status"]


def make_dataset(num_samples: int, input_dim: int, num_classes: int, seed: int):
    import torch

    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(num_samples, input_dim, generator=gen)
    true_w = torch.randn(input_dim, num_classes, generator=gen)
    logits = x @ true_w + 0.1 * torch.randn(num_samples, num_classes, generator=gen)
    y = logits.argmax(dim=1)
    return x, y


def make_model(input_dim: int, num_classes: int):
    import torch

    return torch.nn.Sequential(
        torch.nn.Linear(input_dim, 1024),
        torch.nn.ReLU(),
        torch.nn.Linear(1024, 512),
        torch.nn.ReLU(),
        torch.nn.Linear(512, num_classes),
    )


def train_one(mode: str, x_cpu, y_cpu, epochs: int, batch_size: int, lr: float) -> list[dict]:
    import torch

    device = "cuda" if mode.startswith("gpu") else "cpu"
    use_amp = mode == "gpu_amp_fp16"
    model = make_model(x_cpu.shape[1], int(y_cpu.max().item()) + 1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = torch.nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    rows: list[dict] = []

    n = x_cpu.shape[0]
    for epoch in range(1, epochs + 1):
        if device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        total_loss = 0.0
        correct = 0
        seen = 0
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb = x_cpu[idx].to(device, non_blocking=True)
            yb = y_cpu[idx].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            autocast_ctx = torch.amp.autocast("cuda", dtype=torch.float16) if use_amp else nullcontext()
            with autocast_ctx:
                pred = model(xb)
                loss = loss_fn(pred, yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total_loss += float(loss.detach().cpu()) * xb.shape[0]
            correct += int(pred.argmax(dim=1).eq(yb).sum().detach().cpu())
            seen += xb.shape[0]
        if device == "cuda":
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() / 1024**2
        else:
            peak = 0.0
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rows.append(
            {
                "mode": mode,
                "epoch": epoch,
                "loss": f"{total_loss / seen:.6f}",
                "accuracy": f"{correct / seen:.6f}",
                "epoch_time_ms": f"{elapsed_ms:.3f}",
                "samples_per_s": f"{seen / (elapsed_ms / 1000.0):.3f}",
                "peak_memory_mb": f"{peak:.2f}",
                "status": "ok",
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-samples", type=int, default=50000)
    parser.add_argument("--input-dim", type=int, default=784)
    parser.add_argument("--num-classes", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--skip-cpu", action="store_true")
    args = parser.parse_args()

    import torch

    ensure_dirs()
    set_seed()
    x, y = make_dataset(args.num_samples, args.input_dim, args.num_classes, 2026)
    rows: list[dict] = []

    modes = []
    if not args.skip_cpu:
        modes.append("cpu_fp32")
    if torch.cuda.is_available():
        modes.extend(["gpu_fp32", "gpu_amp_fp16"])
    else:
        rows.append({k: "" for k in FIELDS} | {"mode": "gpu_fp32", "status": "skipped: cuda unavailable"})
        rows.append({k: "" for k in FIELDS} | {"mode": "gpu_amp_fp16", "status": "skipped: cuda unavailable"})

    for mode in modes:
        try:
            rows.extend(train_one(mode, x, y, args.epochs, args.batch_size, args.lr))
        except Exception as exc:
            rows.append({k: "" for k in FIELDS} | {"mode": mode, "status": f"failed: {type(exc).__name__}: {exc}"})

    write_csv(RESULTS_DIR / "mlp_train_log.csv", rows, FIELDS)
    print(RESULTS_DIR / "mlp_train_log.csv")


if __name__ == "__main__":
    main()
