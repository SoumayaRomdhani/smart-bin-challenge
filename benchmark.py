"""Compare the three saved checkpoints on CPU. Run after training from repo root."""
import argparse
import csv
import json
import random
import statistics
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from model import CLASSES, MODELS, load_model
from train import make_loaders, write_csv


@torch.inference_mode()
def confusion(model, loader):
    matrix = torch.zeros((5, 5), dtype=torch.long)
    for images, targets in loader:
        matrix += torch.bincount(5 * targets + model(images).argmax(1), minlength=25).reshape(5, 5)
    return matrix


@torch.inference_mode()
def latencies(models, sample):
    """Batch one, already transformed, four CPU threads. Interleave timed rounds."""
    order = list(models)
    times = {name: [] for name in order}
    rng = random.Random(42)
    for step in range(110):
        rng.shuffle(order)
        for name in order:
            start = time.perf_counter_ns()
            models[name](sample)
            ms = (time.perf_counter_ns() - start) / 1e6
            if step >= 10:
                times[name].append(ms)
    return {name: statistics.median(values) for name, values in times.items()}


def panels(path, title, rows, metrics):
    """Aligned horizontal bars. Each panel labels its own units and scale."""
    image = Image.new("RGB", (820, 64 + 148 * len(metrics)), "white")
    draw = ImageDraw.Draw(image)
    draw.text((24, 16), title, fill="#183048", font_size=24)
    colors = ["#007675", "#3866a1", "#925327"]
    for i, (key, label, scale) in enumerate(metrics):
        y = 60 + 148 * i
        draw.text((24, y), label, fill="#183048", font_size=17)
        high = scale or max(r[key] for r in rows)
        for j, row in enumerate(rows):
            line = y + 33 + 30 * j
            draw.text((24, line), row["model"], fill="#263848", font_size=15)
            draw.rectangle((190, line+3, 680, line+15), fill="#ebeff2")
            draw.rectangle((190, line+3, 190+490*row[key]/high, line+15), fill=colors[j])
            draw.text((694, line), f"{row[key]:.3f}", fill="#263848", font_size=15)
    image.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("benchmark_results"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    out = args.output or args.root / "comparison"
    if out.exists() and any(out.iterdir()):
        parser.error("Choose a fresh --output to preserve the previous comparison")
    torch.set_num_threads(4)
    train, val = make_loaders()
    rows, models = [], {}
    for name in MODELS:
        folder = args.root / name
        summary = json.loads((folder / "summary.json").read_text())
        checkpoint = folder / "model.pt"
        model = models[name] = load_model(checkpoint)
        matrix = confusion(model, val)
        if matrix.tolist() != summary["confusion_matrix"]:
            raise ValueError(f"Saved metrics disagree with checkpoint for {name}")
        train_matrix = confusion(model, train)
        train_acc = train_matrix.diag().sum().item() / train_matrix.sum().item()
        best = summary["best"]
        row = dict(model=name, best_epoch=best["epoch"], val_accuracy=best["val_accuracy"],
                   macro_f1=summary["macro_f1"], train_eval_accuracy=train_acc,
                   gap_pp=100*(train_acc-best["val_accuracy"]), seconds=summary["seconds"],
                   parameters=sum(p.numel() for p in model.parameters()),
                   trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                   checkpoint_mib=checkpoint.stat().st_size / 2**20,
                   plastic_as_glass=matrix[4,1].item(), glass_as_plastic=matrix[1,4].item())
        with (folder / "per_class.csv").open(newline="") as stream:
            for score in csv.DictReader(stream):
                row["f1_"+score["label"]] = float(score["f1"])
        rows.append(row)
    sample = next(iter(val))[0][:1].contiguous()
    latency = latencies(models, sample)
    for row in rows:
        row["cpu_forward_median_ms"] = latency[row["model"]]
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "benchmark.csv", rows)
    panels(out / "performance.png", "Validation performance  /  100 images", rows,
           [("val_accuracy", "Accuracy", 1), ("macro_f1", "Macro F1", 1)] +
           [("f1_"+c, c.title()+" F1", 1) for c in CLASSES])
    panels(out / "resources.png", "Compute and storage  /  CPU benchmark", rows,
           [("seconds", "15 epochs including validation (s)", None),
            ("checkpoint_mib", "Checkpoint size (MiB)", None),
            ("cpu_forward_median_ms", "Single-image forward pass, median (ms)", None)])


if __name__ == "__main__":
    main()
