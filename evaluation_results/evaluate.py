from pathlib import Path
import csv
import hashlib
import json
import sys

import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from model import CLASSES, eval_transform, load_model, predict
from train import make_loaders, write_csv

OUT = Path(__file__).resolve().parent
torch.set_num_threads(4)
checkpoint = Path("sprint4_results/EXP-401/model.pt")
manifest = Path("eda_results/split.csv")
config = json.loads((checkpoint.parent / "config.json").read_text())
assert hashlib.sha256(manifest.read_bytes()).hexdigest() == config["split_sha256"]
validation = make_loaders()[1].dataset
paths = [Path(validation.dataset.samples[i][0]) for i in validation.indices]
labels = torch.tensor([validation.dataset.targets[i] for i in validation.indices])
assert len(paths) == 100 and all(p.is_relative_to("data/train") for p in paths)
model = load_model(checkpoint)

def rgb(path):
    with Image.open(path) as im:
        return im.convert("RGB")

def classify(net):
    return torch.cat([predict(net, [rgb(p) for p in paths[i:i+16]])
                      for i in range(0, len(paths), 16)])

def scores(probs):
    matrix = torch.bincount(5*labels + probs.argmax(1), minlength=25).reshape(5, 5)
    tp = matrix.diag()
    f1 = 2*tp.double() / (matrix.sum(0) + matrix.sum(1))
    return matrix, float(tp.sum())/len(paths), f1

probs = classify(model)
matrix, accuracy, f1 = scores(probs)
pred = probs.argmax(1)
write_csv(OUT/"predictions.csv", [dict(path=p.as_posix(), actual=CLASSES[y],
          predicted=CLASSES[h], probability=float(probs[i,h])) for i,(p,y,h) in
          enumerate(zip(paths, labels, pred))])
write_csv(OUT/"confusion_matrix.csv", [dict(actual=c, **dict(zip(CLASSES,row)))
          for c,row in zip(CLASSES,matrix.tolist())])
write_csv(OUT/"per_class.csv", [dict(label=c, support=int(matrix[i].sum()),
          precision=float(matrix[i,i])/int(matrix[:,i].sum()),
          recall=float(matrix[i,i])/int(matrix[i].sum()), f1=float(f1[i]))
          for i,c in enumerate(CLASSES)])

with open("benchmark_results/comparison/benchmark.csv", newline="") as stream:
    runs = list(csv.DictReader(stream))
for run in runs:
    run["source"] = "benchmark_results/comparison/benchmark.csv"
    if run["model"] == "mobilenet_v3_small":
        run["source"] += " (also baseline_results/summary.json)"
partial = Path("sprint4_results/partial-1epoch/model.pt")
_, pa, pf = scores(classify(load_model(partial)))
for name, epoch, acc, macro, cls, source in [
    ("efficientnet_b0 EXP-401",7,accuracy,float(f1.mean()),f1,checkpoint),
    ("efficientnet_b0 partial",1,pa,float(pf.mean()),pf,partial)]:
    runs.append(dict.fromkeys(runs[0], ""))
    runs[-1].update(model=name,best_epoch=epoch,val_accuracy=acc,macro_f1=macro,
                    source=str(source), **{"f1_"+c:float(v) for c,v in zip(CLASSES,cls)})
write_csv(OUT/"experiments.csv", runs)

# One error per directed confusion, ranked by frequency with deterministic ties.
pairs = sorted({(int(y),int(h)) for y,h in zip(labels,pred) if y != h},
               key=lambda pair: (-int(matrix[pair]), pair))
examples = [next(i for i in range(len(paths)) if (labels[i],pred[i]) == pair)
            for pair in pairs[:6]]
font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 18)
def panel(canvas, i, index, image, title, width, cols):
    x, y = (i%cols)*width, (i//cols)*275
    canvas.paste(image, (x+(width-image.width)//2,y))
    draw = ImageDraw.Draw(canvas)
    draw.text((x+5,y+218), title, fill="black",font=font)
    draw.text((x+5,y+244), paths[index].name, fill="black",font=font)

sheet = Image.new("RGB",(780,275*((len(examples)+2)//3)),"white")
for j,i in enumerate(examples):
    panel(sheet,j,i,ImageOps.contain(rgb(paths[i]),(250,215)),
          f"{CLASSES[labels[i]]} -> {CLASSES[pred[i]]}",260,3)
sheet.save(OUT/"misclassifications.jpg",quality=92)

# Gradient of predicted logit wrt final convolutional feature map.
indices = examples[:2]+[next(i for i in range(len(paths)) if labels[i]==pred[i])]
sheet = Image.new("RGB",(840,275*3),"white")
for j,i in enumerate(indices):
    im = rgb(paths[i])
    features = model.features(eval_transform(im).unsqueeze(0)).detach().requires_grad_()
    logits = model.classifier(model.avgpool(features).flatten(1))
    target = int(pred[i])
    grad, = torch.autograd.grad(logits[0,target],features)
    heat = (grad.mean(dim=(2,3),keepdim=True)*features).sum(dim=1).relu().detach()[0]
    heat = heat / heat.max().clamp_min(1e-12)
    gray = Image.fromarray((heat*255).byte().numpy()).resize((215,215),Image.Resampling.BILINEAR)
    base = im.resize((215,215),Image.Resampling.BILINEAR)
    hot = ImageOps.colorize(gray,black="#18264c",mid="#db5461",white="#ffef69")
    for k,(pic,caption) in enumerate([(base,"Actual "+CLASSES[labels[i]]),
            (hot,"CAM for "+CLASSES[target]),(Image.blend(base,hot,0.45),"Overlay")]):
        panel(sheet,j*3+k,i,pic,caption,280,3)
sheet.save(OUT/"gradcam.jpg",quality=92)
y,h = pairs[0]
report = f"""# Sprint 5 validation evaluation

EXP-401 epoch 7 classified {int(matrix.diag().sum())}/100 validation images correctly. Macro F1 was {float(f1.mean()):.6f}. The original EfficientNet tied on accuracy with macro F1 of 0.828715. The one-epoch partial run scored {pa:.0%} and {float(pf.mean()):.6f} macro F1.

The most frequent directed error was {CLASSES[y]} classified as {CLASSES[h]} ({int(matrix[y,h])} images). The lowest class F1 was {CLASSES[f1.argmin()]} ({float(f1.min()):.4f}). The matrix rows are actual classes and columns are predictions.

The error gallery takes the first manifest example from each of the six most frequent distinct error directions. Grad-CAM shows the first two gallery errors and one correct prediction. Yellow indicates the greatest positive contribution on each individually normalized map. These coarse maps describe model sensitivity and cannot establish the cause of an error.

The fixed seed-42 validation split contains 20 images per class. One image changes overall accuracy by one percentage point and its class recall by five. Checkpoint selection and scoring used the same split. The small F1 advantage does not establish a generalization improvement. No independent test or repeated-seed estimate was obtained. Balanced validation support may differ from deployment class frequencies.

experiments.csv preserves historical benchmark fields. Blank entries indicate unmeasured quantities. The MobileNet baseline and its benchmark entry describe the same result. EXP-401 history contains an interrupted run, and only its saved best checkpoint was evaluated.

Checkpoint SHA-256: {hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
"""
(OUT/"report.md").write_text(report,encoding="utf-8")
print(report)
print(matrix.tolist(), f1.tolist())
