from __future__ import annotations

from collections import defaultdict

from common import PLOTS_DIR, RESULTS_DIR, ensure_dirs, read_csv


def setup_matplotlib():
    try:
        import matplotlib
    except ModuleNotFoundError:
        return None

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def pil_font(size: int, bold: bool = False):
    from PIL import ImageFont

    candidates = [
        r"C:\Windows\Fonts\msyhbd.ttc" if bold else r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            pass
    return ImageFont.load_default()


def pil_canvas(title: str):
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (1200, 675), "white")
    draw = ImageDraw.Draw(img)
    draw.text((50, 32), title, fill=(7, 89, 107), font=pil_font(34, True))
    draw.line((50, 88, 1150, 88), fill=(9, 152, 183), width=3)
    return img, draw


def pil_save_empty(path, title: str, message: str = "No data"):
    img, draw = pil_canvas(title)
    draw.text((520, 320), message, fill=(71, 85, 105), font=pil_font(26))
    img.save(path)


def pil_bar_chart(path, title: str, labels: list[str], values: list[float], ylabel: str = ""):
    img, draw = pil_canvas(title)
    if not values:
        draw.text((520, 320), "No data", fill=(71, 85, 105), font=pil_font(26))
        img.save(path)
        return
    left, top, width, height = 120, 145, 920, 390
    max_v = max(values) or 1.0
    draw.line((left, top + height, left + width, top + height), fill=(100, 116, 139), width=2)
    draw.line((left, top, left, top + height), fill=(100, 116, 139), width=2)
    bar_w = max(28, int(width / max(len(values), 1) * 0.55))
    gap = width / max(len(values), 1)
    colors = [(8, 145, 178), (14, 116, 144), (100, 116, 139), (217, 119, 6)]
    for i, (label, val) in enumerate(zip(labels, values)):
        x = left + int(i * gap + gap * 0.23)
        h = int(height * val / max_v)
        y = top + height - h
        draw.rectangle((x, y, x + bar_w, top + height), fill=colors[i % len(colors)])
        draw.text((x - 8, top + height + 14), label, fill=(51, 65, 85), font=pil_font(18))
        draw.text((x - 4, y - 28), f"{val:.2f}", fill=(15, 23, 42), font=pil_font(17))
    if ylabel:
        draw.text((left, top + height + 54), ylabel, fill=(71, 85, 105), font=pil_font(18))
    img.save(path)


def draw_chip(draw, x, y, color):
    draw.rounded_rectangle((x + 10, y + 12, x + 70, y + 72), radius=10, outline=color, width=4)
    for i in range(4):
        draw.line((x + 2, y + 22 + i * 12, x + 10, y + 22 + i * 12), fill=color, width=3)
        draw.line((x + 70, y + 22 + i * 12, x + 78, y + 22 + i * 12), fill=color, width=3)
        draw.line((x + 22 + i * 12, y + 4, x + 22 + i * 12, y + 12), fill=color, width=3)
        draw.line((x + 22 + i * 12, y + 72, x + 22 + i * 12, y + 80), fill=color, width=3)
    draw.rectangle((x + 30, y + 32, x + 50, y + 52), fill=color)


def draw_grid(draw, x, y, color):
    for r in range(3):
        for c in range(3):
            draw.rectangle((x + c * 24, y + r * 24, x + c * 24 + 18, y + r * 24 + 18), outline=color, width=3)


def draw_bars_icon(draw, x, y, color):
    heights = [30, 52, 42]
    for i, h in enumerate(heights):
        draw.rectangle((x + i * 24, y + 70 - h, x + i * 24 + 14, y + 70), fill=color)
    draw.line((x - 4, y + 70, x + 82, y + 70), fill=color, width=3)


def draw_wave(draw, x, y, color):
    pts = []
    import math

    for i in range(80):
        pts.append((x + i, y + 40 + int(math.sin(i / 8) * 20)))
    draw.line(pts, fill=color, width=4)
    draw.line((x, y + 40, x + 80, y + 40), fill=(203, 213, 225), width=2)


def draw_memory(draw, x, y, color):
    draw.rounded_rectangle((x + 10, y + 16, x + 70, y + 68), radius=8, outline=color, width=4)
    for i in range(4):
        draw.rectangle((x + 18 + i * 12, y + 24, x + 26 + i * 12, y + 60), fill=color)


def draw_card(draw, x, y, w, h, title, value, note, icon):
    accent = (8, 145, 178)
    dark = (15, 23, 42)
    muted = (71, 85, 105)
    draw.rounded_rectangle((x, y, x + w, y + h), radius=22, fill=(248, 253, 255), outline=(186, 225, 234), width=2)
    icon_x, icon_y = x + 22, y + 30
    if icon == "chip":
        draw_chip(draw, icon_x, icon_y, accent)
    elif icon == "grid":
        draw_grid(draw, icon_x, icon_y, accent)
    elif icon == "bars":
        draw_bars_icon(draw, icon_x, icon_y, accent)
    elif icon == "wave":
        draw_wave(draw, icon_x, icon_y, accent)
    else:
        draw_memory(draw, icon_x, icon_y, accent)
    draw.text((x + 125, y + 28), title, fill=dark, font=pil_font(24, True))
    draw.text((x + 125, y + 70), value, fill=accent, font=pil_font(38, True))
    draw.text((x + 125, y + 125), note, fill=muted, font=pil_font(18))


def plot_visual_summary():
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (1500, 900), "white")
    draw = ImageDraw.Draw(img)
    draw.text((70, 42), "异构计算实验结果可视化总览", fill=(7, 89, 107), font=pil_font(42, True))
    draw.text((72, 96), "基础 benchmark + Qwen 实际应用 + CUDA 底层算子补充实验", fill=(71, 85, 105), font=pil_font(23))
    draw.line((70, 138, 1430, 138), fill=(8, 145, 178), width=4)

    mat = [r for r in read_csv(RESULTS_DIR / "matmul_benchmark.csv") if r.get("status") == "ok"]
    precision = read_csv(RESULTS_DIR / "precision_compare.csv")
    mlp = [r for r in read_csv(RESULTS_DIR / "mlp_train_log.csv") if r.get("status") == "ok"]
    qwen = [r for r in read_csv(RESULTS_DIR / "qwen_infer_benchmark.csv") if r.get("status") == "ok"]
    rms = [r for r in read_csv(RESULTS_DIR / "rmsnorm_benchmark.csv") if r.get("status", "").startswith("ok")]
    int8 = [r for r in read_csv(RESULTS_DIR / "int8_linear_benchmark.csv") if r.get("status", "").startswith("ok")]

    max_mat = max([f(r, "speedup_vs_cpu_fp32") for r in mat], default=0)
    max_pre = max([f(r, "speedup") for r in precision], default=0)
    best_mlp = max([f(r, "accuracy") for r in mlp], default=0)
    max_qwen = max([f(r, "tokens_per_s") for r in qwen], default=0)
    max_rms = max([f(r, "speedup_vs_two_kernel") for r in rms], default=0)
    comp = max([f(r, "compression_ratio") for r in int8], default=0)

    cards = [
        ("矩阵乘 GPU 加速", f"{max_mat:.1f}x", "vs CPU FP32 最高加速比", "chip"),
        ("FP16 性能收益", f"{max_pre:.1f}x", "矩阵乘 FP16 vs FP32", "grid"),
        ("MLP 训练收敛", f"{best_mlp * 100:.1f}%", "最高训练 accuracy", "bars"),
        ("Qwen 推理吞吐", f"{max_qwen:.1f}", "最高 decode tokens/s", "chip"),
        ("RMSNorm 融合", f"{max_rms:.2f}x", "fused vs two-kernel", "wave"),
        ("INT8 权重压缩", f"{comp:.2f}x", "weight-only storage ratio", "memory"),
    ]
    for i, card in enumerate(cards):
        row, col = divmod(i, 3)
        draw_card(draw, 70 + col * 470, 180 + row * 310, 420, 245, *card)

    draw.text((76, 820), "注：INT8 Linear 为 naive dequant demo，主要展示权重压缩；Qwen 长上下文 OOM 已作为实验局限记录。", fill=(100, 116, 139), font=pil_font(20))
    img.save(PLOTS_DIR / "experiment_visual_summary.png")


def pil_line_chart(path, title: str, series: dict[str, tuple[list[float], list[float]]], ylabel: str = ""):
    img, draw = pil_canvas(title)
    all_x = [x for xs, _ in series.values() for x in xs]
    all_y = [y for _, ys in series.values() for y in ys]
    if not all_x or not all_y:
        draw.text((520, 320), "No data", fill=(71, 85, 105), font=pil_font(26))
        img.save(path)
        return
    left, top, width, height = 120, 145, 920, 390
    min_x, max_x = min(all_x), max(all_x)
    min_y, max_y = 0.0, max(all_y) * 1.1 if max(all_y) else 1.0
    draw.line((left, top + height, left + width, top + height), fill=(100, 116, 139), width=2)
    draw.line((left, top, left, top + height), fill=(100, 116, 139), width=2)
    colors = [(8, 145, 178), (217, 119, 6), (100, 116, 139), (14, 116, 144)]

    def px(x):
        return left + int((x - min_x) / max(max_x - min_x, 1e-9) * width)

    def py(y):
        return top + height - int((y - min_y) / max(max_y - min_y, 1e-9) * height)

    for si, (name, (xs, ys)) in enumerate(series.items()):
        pts = [(px(x), py(y)) for x, y in zip(xs, ys)]
        if len(pts) >= 2:
            draw.line(pts, fill=colors[si % len(colors)], width=4)
        for p in pts:
            draw.ellipse((p[0] - 5, p[1] - 5, p[0] + 5, p[1] + 5), fill=colors[si % len(colors)])
        draw.text((830, 140 + si * 30), name, fill=colors[si % len(colors)], font=pil_font(18, True))
    draw.text((left, top + height + 18), f"{min_x:g}", fill=(71, 85, 105), font=pil_font(16))
    draw.text((left + width - 40, top + height + 18), f"{max_x:g}", fill=(71, 85, 105), font=pil_font(16))
    if ylabel:
        draw.text((left, top + height + 54), ylabel, fill=(71, 85, 105), font=pil_font(18))
    img.save(path)


def make_pil_plots():
    plot_visual_summary()
    rows = [r for r in read_csv(RESULTS_DIR / "matmul_benchmark.csv") if r.get("status") == "ok" and r.get("device") == "cuda"]
    series = defaultdict(lambda: ([], []))
    for r in rows:
        xs, ys = series[r.get("dtype", "cuda")]
        xs.append(float(r["matrix_size"]))
        ys.append(f(r, "speedup_vs_cpu_fp32"))
    pil_line_chart(PLOTS_DIR / "matmul_cpu_gpu_speedup.png", "CPU/GPU 矩阵乘加速比", dict(series), "Speedup vs CPU FP32")

    rows = [r for r in read_csv(RESULTS_DIR / "precision_compare.csv") if r.get("matrix_size")]
    pil_line_chart(
        PLOTS_DIR / "precision_fp32_fp16.png",
        "FP32/FP16 性能对比",
        {
            "FP32 ms": ([float(r["matrix_size"]) for r in rows], [f(r, "fp32_ms") for r in rows]),
            "FP16 ms": ([float(r["matrix_size"]) for r in rows], [f(r, "fp16_ms") for r in rows]),
        },
        "Time (ms)",
    )

    rows = [r for r in read_csv(RESULTS_DIR / "mlp_train_log.csv") if r.get("status") == "ok"]
    series = defaultdict(lambda: ([], []))
    for r in rows:
        xs, ys = series[r.get("mode", "mode")]
        xs.append(float(r["epoch"]))
        ys.append(f(r, "loss"))
    pil_line_chart(PLOTS_DIR / "mlp_training_curve.png", "MLP 训练 loss 曲线", dict(series), "Loss")

    qrows = [r for r in read_csv(RESULTS_DIR / "qwen_infer_benchmark.csv") if r.get("status") == "ok"]
    for metric, filename, title, ylabel in [
        ("tokens_per_s", "qwen_tokens_per_s.png", "Qwen decode 吞吐", "tokens/s"),
        ("peak_memory_mb", "qwen_memory_usage.png", "Qwen 显存占用", "Peak memory (MB)"),
    ]:
        series = defaultdict(lambda: ([], []))
        grouped = defaultdict(list)
        for r in qrows:
            grouped[(r["dtype"], float(r["input_length"]))].append(f(r, metric))
        for (dtype, length), vals in grouped.items():
            xs, ys = series[dtype]
            xs.append(length)
            ys.append(sum(vals) / len(vals))
        pil_line_chart(PLOTS_DIR / filename, title, dict(series), ylabel)

    rrows = [r for r in read_csv(RESULTS_DIR / "rmsnorm_benchmark.csv") if r.get("status", "").startswith("ok")]
    pil_bar_chart(PLOTS_DIR / "rmsnorm_speedup.png", "RMSNorm kernel 对比", [r["implementation"] for r in rrows], [f(r, "mean_ms") for r in rrows], "Mean time (ms)")

    irows = [r for r in read_csv(RESULTS_DIR / "int8_linear_benchmark.csv") if r.get("status", "").startswith("ok")]
    if irows:
        r = irows[0]
        pil_bar_chart(PLOTS_DIR / "int8_linear_memory.png", "INT8 Weight-only 存储压缩", ["FP16", "INT8"], [f(r, "fp16_storage_mb"), f(r, "int8_storage_mb")], "Storage (MB)")
    else:
        pil_save_empty(PLOTS_DIR / "int8_linear_memory.png", "INT8 Weight-only 存储压缩")


def save_empty(plt, path, title: str, message: str = "No data"):
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    ax.axis("off")
    ax.set_title(title)
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=14)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def f(row, key, default=0.0):
    try:
        return float(row.get(key, "") or default)
    except ValueError:
        return default


def plot_matmul(plt):
    rows = [r for r in read_csv(RESULTS_DIR / "matmul_benchmark.csv") if r.get("status") == "ok"]
    path = PLOTS_DIR / "matmul_cpu_gpu_speedup.png"
    if not rows:
        return save_empty(plt, path, "CPU/GPU 矩阵乘加速比")
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    for dtype in ["fp32", "fp16", "bf16"]:
        data = [r for r in rows if r["device"] == "cuda" and r["dtype"] == dtype]
        data.sort(key=lambda r: int(r["matrix_size"]))
        if data:
            ax.plot([int(r["matrix_size"]) for r in data], [f(r, "speedup_vs_cpu_fp32") for r in data], marker="o", label=f"GPU {dtype.upper()}")
    ax.set_title("CPU/GPU 矩阵乘加速比")
    ax.set_xlabel("Matrix size N")
    ax.set_ylabel("Speedup vs CPU FP32")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_precision(plt):
    rows = read_csv(RESULTS_DIR / "precision_compare.csv")
    path = PLOTS_DIR / "precision_fp32_fp16.png"
    if not rows:
        return save_empty(plt, path, "FP32/FP16 性能与误差对比")
    sizes = [int(r["matrix_size"]) for r in rows if r.get("matrix_size")]
    fp32 = [f(r, "fp32_ms") for r in rows if r.get("matrix_size")]
    fp16 = [f(r, "fp16_ms") for r in rows if r.get("matrix_size")]
    err = [f(r, "mean_abs_error") for r in rows if r.get("matrix_size")]
    fig, ax1 = plt.subplots(figsize=(8, 4.5), dpi=150)
    ax1.plot(sizes, fp32, marker="o", label="FP32 ms")
    ax1.plot(sizes, fp16, marker="o", label="FP16 ms")
    ax1.set_xlabel("Matrix size N")
    ax1.set_ylabel("Time (ms)")
    ax1.grid(True, alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(sizes, err, marker="s", color="#d97706", label="Mean abs error")
    ax2.set_ylabel("Mean abs error")
    ax1.set_title("FP32/FP16 性能与误差对比")
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_mlp(plt):
    rows = [r for r in read_csv(RESULTS_DIR / "mlp_train_log.csv") if r.get("status") == "ok"]
    path = PLOTS_DIR / "mlp_training_curve.png"
    if not rows:
        return save_empty(plt, path, "MLP 训练曲线")
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    by_mode = defaultdict(list)
    for r in rows:
        by_mode[r["mode"]].append(r)
    for mode, data in by_mode.items():
        data.sort(key=lambda r: int(r["epoch"]))
        ax.plot([int(r["epoch"]) for r in data], [f(r, "loss") for r in data], marker="o", label=mode)
    ax.set_title("MLP 训练 loss 曲线")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_qwen(plt):
    rows = [r for r in read_csv(RESULTS_DIR / "qwen_infer_benchmark.csv") if r.get("status") == "ok"]
    for metric, filename, ylabel, title in [
        ("tokens_per_s", "qwen_tokens_per_s.png", "tokens/s", "Qwen decode 吞吐"),
        ("peak_memory_mb", "qwen_memory_usage.png", "Peak memory (MB)", "Qwen 显存占用"),
    ]:
        path = PLOTS_DIR / filename
        if not rows:
            save_empty(plt, path, title)
            continue
        fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
        by_dtype = defaultdict(list)
        for r in rows:
            by_dtype[r["dtype"]].append(r)
        for dtype, data in by_dtype.items():
            grouped = defaultdict(list)
            for r in data:
                grouped[int(r["input_length"])].append(f(r, metric))
            xs = sorted(grouped)
            ys = [sum(grouped[x]) / len(grouped[x]) for x in xs]
            ax.plot(xs, ys, marker="o", label=dtype.upper())
        ax.set_title(title)
        ax.set_xlabel("Input length")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


def plot_rmsnorm(plt):
    rows = [r for r in read_csv(RESULTS_DIR / "rmsnorm_benchmark.csv") if r.get("status", "").startswith("ok")]
    path = PLOTS_DIR / "rmsnorm_speedup.png"
    if not rows:
        return save_empty(plt, path, "RMSNorm speedup")
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    labels = [r["implementation"] for r in rows]
    values = [f(r, "mean_ms") for r in rows]
    ax.bar(labels, values, color=["#94a3b8", "#0891b2"][: len(values)])
    ax.set_ylabel("Mean time (ms)")
    ax.set_title("RMSNorm kernel 对比")
    ax.tick_params(axis="x", rotation=12)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_int8(plt):
    rows = read_csv(RESULTS_DIR / "int8_linear_benchmark.csv")
    path = PLOTS_DIR / "int8_linear_memory.png"
    ok = [r for r in rows if r.get("status", "").startswith("ok")]
    if not ok:
        return save_empty(plt, path, "INT8 Linear storage")
    r = ok[0]
    fig, ax = plt.subplots(figsize=(6, 4.2), dpi=150)
    ax.bar(["FP16 weight", "INT8 weight-only"], [f(r, "fp16_storage_mb"), f(r, "int8_storage_mb")], color=["#64748b", "#0891b2"])
    ax.set_ylabel("Storage (MB)")
    ax.set_title("INT8 Weight-only 存储压缩")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    plt = setup_matplotlib()
    if plt is None:
        make_pil_plots()
        print(PLOTS_DIR)
        return
    plot_visual_summary()
    plot_matmul(plt)
    plot_precision(plt)
    plot_mlp(plt)
    plot_qwen(plt)
    plot_rmsnorm(plt)
    plot_int8(plt)
    print(PLOTS_DIR)


if __name__ == "__main__":
    main()
