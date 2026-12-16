"""Run from the competition repository using its virtual environment."""
import csv
import hashlib
import itertools
import json
import platform
import sys
from pathlib import Path
from time import perf_counter

import PIL
import torch
import torchvision
from PIL import Image

sys.path.insert(0, str(Path.cwd()))
from model import CLASSES, eval_transform, load_model

out = Path(__file__).resolve().parent
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)
models = dict(E="sprint4_results/EXP-401/model.pt",
              B="benchmark_results/efficientnet_b0/model.pt",
              M="benchmark_results/mobilenet_v3_small/model.pt",
              R="benchmark_results/resnet18/model.pt")

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write_csv(name, rows):
    with (out / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

manifest = Path("eda_results/split.csv")
assert digest(manifest) == json.loads(Path(models["E"]).with_name("config.json").read_text())["split_sha256"]
with manifest.open(newline="") as f:
    samples = [row for row in csv.DictReader(f) if row["split"] == "validation"]
targets = torch.tensor([CLASSES.index(row["label"]) for row in samples])
assert targets.bincount().tolist() == [20]*5
images = []
for row in samples:
    path = Path(row["path"])
    assert path.resolve().is_relative_to(Path("data/train").resolve()) and path.parent.name == row["label"]
    with Image.open(path) as image:
        images.append(eval_transform(image.convert("RGB")))
batch = torch.stack(images)
metadata = dict(manifest=digest(manifest), inputs=hashlib.sha256(batch.numpy().tobytes()).hexdigest(),
                classes=CLASSES, torch=str(torch.__version__), torchvision=str(torchvision.__version__),
                pillow=PIL.__version__, processor=platform.processor(), batch_size=8, threads=4,
                model_code=digest("model.py"), script=digest(__file__),
                checkpoints={k:digest(v) for k,v in models.items()})
(out/"metadata.json").write_text(json.dumps(metadata, indent=2))
cache = out/"cache"
cache.mkdir(exist_ok=True)
key = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()[:16]
probs, costs = {}, {}
with torch.inference_mode():
    for name, path in models.items():
        file = cache/f"{name}-{key}.pt"
        if file.exists():
            probs[name], costs[name] = torch.load(file)
            continue
        net = load_model(path)
        net(batch[:8])
        probs[name], costs[name] = [], []
        for flip in (False, True):
            start = perf_counter()
            chunks = []
            for x in batch.split(8):
                chunks.append(net(x.flip([-1]) if flip else x).softmax(1))
            probs[name].append(torch.cat(chunks))
            costs[name].append((perf_counter()-start)*1000/len(samples))
        torch.save((probs[name], costs[name]), file.with_suffix(".tmp"))
        file.with_suffix(".tmp").replace(file)
        print("Cached", name, flush=True)

# Singles, every equal pair, equal four-way and two fixed EXP-heavy alternatives.
recipes = [{n:1} for n in models]
recipes += [dict.fromkeys(pair,1) for pair in itertools.combinations(models,2)]
recipes += [dict.fromkeys(models,1), dict(E=2,R=1), dict(E=3,B=1,M=1,R=1)]
ranked, matrices, predictions = [], [], []
base = probs["E"][0].argmax(1)
for weights, tta in itertools.product(recipes, (False, True)):
    name = "+".join(n if w==1 else f"{w}{n}" for n,w in weights.items()) + (" flip-TTA" if tta else "")
    scores = sum(w * (sum(probs[n])/2 if tta else probs[n][0]) for n,w in weights.items()) / sum(weights.values())
    pred = scores.argmax(1)
    matrix = torch.bincount(5*targets+pred,minlength=25).reshape(5,5)
    tp = matrix.diag().double()
    row = dict(candidate=name,accuracy=tp.sum().item()/100,
               macro_f1=(2*tp/(matrix.sum(0)+matrix.sum(1))).mean().item(),
               ms_per_image=sum(sum(costs[n]) if tta else costs[n][0] for n in weights),
               fixed_vs_E=int(((base!=targets)&(pred==targets)).sum()),
               lost_vs_E=int(((base==targets)&(pred!=targets)).sum()))
    row.update({"recall_"+c:v for c,v in zip(CLASSES,(tp/matrix.sum(1)).tolist())})
    ranked.append(row)
    for c, counts in zip(CLASSES,matrix.tolist()):
        matrices.append(dict(candidate=name, actual=c, **dict(zip(CLASSES,counts))))
    for sample, label in zip(samples,pred.tolist()):
        predictions.append(dict(candidate=name,path=sample["path"],actual=sample["label"],predicted=CLASSES[label]))
ranked.sort(key=lambda r:(-r["accuracy"],-r["macro_f1"],r["ms_per_image"]))
write_csv("ranking.csv",ranked)
write_csv("confusions.csv",matrices)
write_csv("predictions.csv",predictions)
