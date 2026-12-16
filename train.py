"""Train a challenge model using the fixed Sprint 1 manifest."""
import argparse
import copy
import csv
import hashlib
import json
import os
import platform
import random
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torch import nn
from torch.utils.data import DataLoader, Subset
import torchvision
from torchvision import transforms as T
from torchvision.datasets import ImageFolder

from model import CLASSES, MODELS, build_model, eval_transform, load_model, predict, save_model

MODEL = "mobilenet_v3_small"
EPOCHS, BATCH_SIZE, SEED = 15, 32, 42
LEARNING_RATE = 0.001
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
OUT = Path("baseline_results")
train_transform = eval_transform


def augmentation(preset):
    if preset == "none":
        return eval_transform
    resize, tensor, normalize = eval_transform.transforms
    spatial = [resize]
    if preset == "moderate":
        spatial += [T.RandomResizedCrop(resize.size, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
                    T.RandomAffine(0, translate=(0.04, 0.04), scale=(0.96, 1.04))]
    return T.Compose(spatial + [T.RandomHorizontalFlip(), T.RandomRotation(8),
                                T.ColorJitter(0.1, 0.1, 0.1, 0.02), tensor, normalize])


def make_loaders(val_share=0.2, seed=SEED, batch_size=BATCH_SIZE, preset="none"):
    """The manifest fixes membership. The seed controls training order only."""
    dataset = ImageFolder("data/train", transform=eval_transform)
    if dataset.classes != CLASSES or val_share != 0.2:
        raise ValueError("Expected the official classes and fixed 80/20 manifest")
    index = {Path(path).as_posix(): i for i, (path, _) in enumerate(dataset.samples)}
    ids = {"train": [], "validation": []}
    groups = {}
    with open("eda_results/split.csv", newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            path, split, group = row["path"], row["split"], row["group"]
            i = index.pop(path)  # rejects unknown paths and repeated entries
            if CLASSES[dataset.targets[i]] != row["label"] or groups.setdefault(group, split) != split:
                raise ValueError(f"Label mismatch or duplicate-group leakage at {path}")
            ids[split].append(i)
    if index:
        raise ValueError("Manifest omits training images")
    for split, count in (("train", 80), ("validation", 20)):
        labels = [dataset.targets[i] for i in ids[split]]
        if any(labels.count(c) != count for c in range(len(CLASSES))):
            raise ValueError(f"Unexpected class counts in {split}")
    training = copy.copy(dataset)
    training.transform = augmentation(preset)
    return (DataLoader(Subset(training, ids["train"]), batch_size, shuffle=True,
                       generator=torch.Generator().manual_seed(seed)),
            DataLoader(Subset(dataset, ids["validation"]), batch_size))


def run_epoch(model, loader, loss_fn, optimizer=None):
    training = optimizer is not None
    model.train(training)
    if training:
        # Keep batch-normalization buffers in frozen backbone blocks fixed.
        for block in model.modules():
            if block is model:
                continue
            if list(block.parameters()) and not any(p.requires_grad for p in block.parameters()):
                block.eval()
    total = 0.0
    matrix = torch.zeros((5, 5), dtype=torch.long)
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = loss_fn(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total += loss.item() * len(labels)
            pairs = (labels * 5 + logits.detach().argmax(1)).cpu()
            matrix += torch.bincount(pairs, minlength=25).reshape(5, 5)
    return total / len(loader.dataset), matrix.diag().sum().item() / len(loader.dataset), matrix


def train_one_epoch(model, loader, optimizer, loss_fn):
    return run_epoch(model, loader, loss_fn, optimizer)[0]


def evaluate(model, loader):
    return run_epoch(model, loader, nn.CrossEntropyLoss())[1]


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plots(history, matrix, name, out):
    """Draw directly with Pillow, already required by the challenge."""
    ink, teal, orange = "#243447", "#007c83", "#ac5020"
    image = Image.new("RGB", (860, 340), "white")
    draw = ImageDraw.Draw(image)
    draw.text((28, 12), f"{name}  /  Learning curves", fill=ink, font_size=22)
    draw.text((600, 18), "Training", fill=teal, font_size=16)
    draw.text((691, 18), "Validation", fill=orange, font_size=16)
    for n, metric in enumerate(("loss", "accuracy")):
        left = 55 + 420 * n
        high = 1 if n else max(row[s + metric] for row in history for s in ("train_", "val_")) * 1.05
        draw.text((left, 62), ("Cross-entropy loss", "Accuracy")[n], fill=ink, font_size=16)
        for tick in range(5):
            y = 270 - tick * 43
            draw.line((left, y, left + 320, y), fill="#d8dfe4")
            draw.text((left-39, y-7), f"{high*tick/4:.2f}", fill=ink)
        for prefix, color in (("train_", teal), ("val_", orange)):
            points = [(left + i*320/max(1, len(history)-1), 270 - 172*r[prefix+metric]/high)
                      for i, r in enumerate(history)]
            draw.line(points + [points[-1]], fill=color, width=3)
        for epoch in sorted({1, *range(5, len(history)+1, 5), len(history)}):
            draw.text((left + (epoch-1)*320/max(1, len(history)-1)-4, 278), str(epoch), fill=ink)
        draw.text((left+145, 298), "Epoch", fill=ink)
    image.save(out / "learning_curves.png")
    image = Image.new("RGB", (600, 435), "white")
    draw = ImageDraw.Draw(image)
    draw.text((22, 15), "Validation confusion matrix", fill=ink, font_size=22)
    draw.text((23, 51), "Rows: actual material    Columns: predicted material", fill=ink, font_size=16)
    for i, label in enumerate(CLASSES):
        draw.text((125+90*i, 91), label, fill=ink)
        draw.text((22, 135+58*i), label, fill=ink, font_size=15)
        for j, value in enumerate(matrix[i].tolist()):
            x, y = 110+90*j, 115+58*i
            v = value / max(1, matrix.max().item())
            draw.rectangle((x,y,x+88,y+56), fill=(int(240-217*v), int(247-140*v), int(249-129*v)))
            draw.text((x+44,y+28), str(value), anchor="mm", fill="white" if v>.65 else ink, font_size=18)
    image.save(out / "confusion_matrix.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", "--architecture", choices=MODELS, default=MODEL)
    parser.add_argument("--output", type=Path, help="Fresh directory for checkpoint and reports")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--backbone-lr", type=float, default=None)
    parser.add_argument("--augmentation", choices=("none", "light", "moderate"), default="none")
    parser.add_argument("--fine-tune", choices=("head", "last", "full", "progressive"), default="head")
    parser.add_argument("--unfreeze-every", type=int, default=3,
                        help="Progressive mode starts head-only and enables one more stage per interval")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="Sprint 3 AdamW default")
    parser.add_argument("--dropout", type=float, default=None, help="Override architecture head dropout")
    parser.add_argument("--label-smoothing", type=float, default=0)
    parser.add_argument("--scheduler", choices=("none", "cosine", "step"), default="none")
    parser.add_argument("--step-size", type=int, default=5)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--early-stopping", type=int, default=0, help="Patience in epochs, 0 disables")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.unfreeze_every, args.step_size) < 1:
        parser.error("Epoch, batch and interval counts must be positive")
    if (args.lr <= 0 or args.backbone_lr is not None and args.backbone_lr <= 0
            or args.weight_decay < 0 or args.early_stopping < 0 or not 0 < args.gamma <= 1
            or not 0 <= args.label_smoothing <= 1 or args.dropout is not None and not 0 <= args.dropout < 1):
        parser.error("Invalid optimization parameter")
    out = args.output or (OUT if args.model == MODEL else Path("benchmark_results") / args.model)
    checkpoint = Path("model.pt") if args.output is None and args.model == MODEL else out / "model.pt"
    if out.exists() and any(out.iterdir()):
        parser.error(f"{out} already contains results. Choose a fresh --output directory.")
    if checkpoint.exists():
        parser.error(f"{checkpoint} exists. Choose a fresh --output directory.")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    train, val = make_loaders(seed=args.seed, batch_size=args.batch_size, preset=args.augmentation)
    model = build_model(args.model, pretrained=True).to(DEVICE)
    if args.model == "resnet18":
        head = model.fc
        stages = [nn.ModuleList([model.conv1, model.bn1]), model.layer1, model.layer2, model.layer3, model.layer4]
        if args.dropout is not None:
            # Parameterless dropout preserves the official fc checkpoint keys.
            head.register_forward_pre_hook(lambda module, inputs: (
                nn.functional.dropout(inputs[0], args.dropout, module.training),))
    else:
        head = model.classifier
        stages = list(model.features)
        if args.dropout is not None:
            for layer in head.modules():
                if isinstance(layer, nn.Dropout):
                    layer.p = args.dropout
    groups = [dict(params=head.parameters(), lr=args.lr)]
    if args.fine_tune != "head":
        groups.append(dict(params=[p for stage in stages for p in stage.parameters()],
                           lr=args.backbone_lr if args.backbone_lr is not None else args.lr))
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    scheduler = None
    if args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    elif args.scheduler == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, args.step_size, args.gamma)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    validation_loss = nn.CrossEntropyLoss()
    out.mkdir(parents=True, exist_ok=True)
    config = dict(vars(args), output=str(out), device=DEVICE, torch=torch.__version__,
                  torchvision=torchvision.__version__, optimizer="AdamW", weights="DEFAULT",
                  train_transform=str(train.dataset.dataset.transform), val_transform=str(eval_transform),
                  split_sha256=hashlib.sha256(Path("eda_results/split.csv").read_bytes()).hexdigest())
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    best, history = (-1, 0), []
    start = time.perf_counter()
    for epoch in range(1, args.epochs+1):
        enabled = {"head": 0, "last": 1, "full": len(stages),
                   "progressive": min(len(stages), (epoch-1)//args.unfreeze_every)}[args.fine_tune]
        for index, stage in enumerate(stages):
            stage.requires_grad_(index >= len(stages)-enabled)
        tick = time.perf_counter()
        loss, acc, _ = run_epoch(model, train, criterion, optimizer)
        training_seconds = time.perf_counter() - tick
        val_loss, val_acc, _ = run_epoch(model, val, validation_loss)
        row = dict(epoch=epoch, unfrozen_stages=enabled,
                   backbone_lr=optimizer.param_groups[-1]["lr"] if enabled else None, train_loss=loss, train_accuracy=acc, val_loss=val_loss,
                   val_accuracy=val_acc, learning_rate=optimizer.param_groups[0]["lr"],
                   training_seconds=training_seconds, epoch_seconds=time.perf_counter()-tick)
        history.append(row)
        if (val_acc, -val_loss) > best:
            best, best_epoch = (val_acc, -val_loss), epoch
            save_model(model, args.model, checkpoint)
        write_csv(out / "history.csv", history)
        print(f"Epoch {epoch:2d}  train {acc:.1%}  validation {val_acc:.1%}", flush=True)
        if scheduler:
            scheduler.step()
        if args.early_stopping and epoch-best_epoch >= args.early_stopping:
            break
    seconds = time.perf_counter()-start
    restored = load_model(checkpoint).to(DEVICE)
    _, restored_acc, matrix = run_epoch(restored, val, validation_loss)
    with Image.open(val.dataset.dataset.samples[val.dataset.indices[0]][0]) as image:
        probs = predict(restored, [image])
    if restored_acc != best[0] or probs.shape != (1, 5) or not torch.allclose(probs.sum(1), torch.ones(1)):
        raise RuntimeError("Checkpoint verification failed")
    scores = []
    for i, label in enumerate(CLASSES):
        tp = matrix[i,i].item()
        support, predicted = matrix[i].sum().item(), matrix[:,i].sum().item()
        scores.append(dict(label=label, precision=tp/max(1,predicted), recall=tp/support,
                           f1=2*tp/(predicted+support), support=support))
    write_csv(out / "per_class.csv", scores)
    plots(history, matrix, args.model, out)
    clean = copy.copy(train.dataset.dataset)
    clean.transform = eval_transform
    clean_loader = DataLoader(Subset(clean, train.dataset.indices), args.batch_size)
    train_acc = evaluate(restored, clean_loader)
    summary = dict(train_eval_accuracy=train_acc, gap_pp=100*(train_acc-restored_acc), best=history[best_epoch-1], seconds=seconds, device=DEVICE,
                   hardware=torch.cuda.get_device_name() if DEVICE=="cuda" else platform.processor(),
                   macro_f1=sum(r["f1"] for r in scores)/len(scores), confusion_matrix=matrix.tolist())
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()

