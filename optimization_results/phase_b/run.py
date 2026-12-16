"""One controlled EXP-401 fine-tune. Run from the repository root."""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from time import perf_counter

import torch

sys.path.insert(0, str(Path.cwd()))
import train
from model import CLASSES, load_model, save_model

parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, required=True)
out = parser.parse_args().output
out.mkdir(parents=True, exist_ok=True)
if any(p.name != "run.py" for p in out.iterdir()):
    parser.error("Choose a fresh output directory")
source = Path("sprint4_results/EXP-401/model.pt")
manifest = Path("eda_results/split.csv")
split_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
assert split_hash == json.loads(source.with_name("config.json").read_text())["split_sha256"]
start = perf_counter()
random.seed(42)
torch.manual_seed(42)
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)
train.DEVICE = "cpu"
training, validation = train.make_loaders(seed=42, batch_size=32, preset="light")
net = load_model(source)
net.requires_grad_(False)
net.features[-2:].requires_grad_(True)
net.classifier.requires_grad_(True)
frozen = {k:v.clone() for k,v in net.features[:-2].state_dict().items()}
optimizer = torch.optim.AdamW([dict(params=net.features[-2:].parameters(), lr=1e-5),
                              dict(params=net.classifier.parameters(), lr=1e-4)], weight_decay=1e-4)
criterion = torch.nn.CrossEntropyLoss()

def metrics(model):
    loss, accuracy, matrix = train.run_epoch(model, validation, criterion)
    tp = matrix.diag().double()
    return dict(val_loss=loss, accuracy=accuracy, macro_f1=(2*tp/(matrix.sum(0)+matrix.sum(1))).mean().item(),
                recall=dict(zip(CLASSES,(tp/matrix.sum(1)).tolist())), matrix=matrix.tolist())

baseline = metrics(net)
history = []
best = (-1, 0)
best_epoch = 0
reason = "10 epochs"
checkpoint = out/"best.pt"
for epoch in range(1,11):
    tick = perf_counter()
    loss, acc, _ = train.run_epoch(net, training, criterion, optimizer)
    training_seconds = perf_counter()-tick
    result = metrics(net)
    assert all(torch.equal(v, frozen[k]) for k,v in net.features[:-2].state_dict().items())
    row = dict(epoch=epoch, train_loss=loss, train_accuracy=acc, val_loss=result["val_loss"],
               val_accuracy=result["accuracy"], macro_f1=result["macro_f1"],
               training_seconds=training_seconds, epoch_seconds=perf_counter()-tick)
    history.append(row)
    key = (result["accuracy"], -result["val_loss"])
    if key > best:
        best, best_epoch = key, epoch
        save_model(net, "efficientnet_b0", checkpoint.with_suffix(".tmp"))
        checkpoint.with_suffix(".tmp").replace(checkpoint)
    train.write_csv(out/"history.csv", history)
    print(row, flush=True)
    if epoch-best_epoch >= 3:
        reason = "patience 3"
        break
    if perf_counter()-start + 1.2*max(r["epoch_seconds"] for r in history)+15 >= 600:
        reason = "time budget"
        break
restored = metrics(load_model(checkpoint))
assert (restored["accuracy"], -restored["val_loss"]) == best
summary = dict(baseline=baseline, candidate=restored, best_epoch=best_epoch, stop=reason,
               training_seconds=sum(r["training_seconds"] for r in history), wall_seconds=perf_counter()-start,
               split_sha256=split_hash, source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
               classes=CLASSES, torch=str(torch.__version__), torchvision=str(train.torchvision.__version__))
(out/"summary.json").write_text(json.dumps(summary, indent=2))
