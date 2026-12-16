"""Audit data/train only. Run from the repository root with python eda.py."""
import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps


CLASSES = ("cardboard", "glass", "metal", "paper", "plastic")
SEED = 42
THRESHOLD = 5  # Hamming distance on a 64-bit horizontal difference hash


def table(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def inspect(path):
    """Fully decode the image. Statistics use the displayed RGB pixels, 0–255."""
    with Image.open(path) as source:
        mode = source.mode
        rgb = ImageOps.exif_transpose(source).convert("RGB")
    pixels = np.asarray(rgb)
    gray = rgb.convert("L")
    small = np.asarray(gray.resize((9, 8), Image.Resampling.LANCZOS))
    bits = np.packbits(small[:, 1:] > small[:, :-1])
    row = dict(path=path.as_posix(), label=path.parent.name, width=rgb.width,
               height=rgb.height, mode=mode, brightness=float(np.mean(gray)),
               contrast=float(np.std(gray)), bytes_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
               rgb_sha256=hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest(),
               dhash=bits.tobytes().hex())
    for channel, plane in zip("RGB", pixels.transpose(2, 0, 1)):
        row[channel] = float(plane.mean())
        row[channel + "_std"] = float(plane.std())
    return row


def duplicates(rows):
    """Join all connected duplicate pairs, including transitive matches."""
    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    pairs = []
    hashes = [int(row["dhash"], 16) for row in rows]
    for i, a in enumerate(rows):
        for j in range(i):
            b = rows[j]
            distance = (hashes[i] ^ hashes[j]).bit_count()
            exact = a["rgb_sha256"] == b["rgb_sha256"]
            if exact or distance <= THRESHOLD:
                kind = "near"
                if exact:
                    kind = "byte-identical" if a["bytes_sha256"] == b["bytes_sha256"] else "pixel-identical"
                pairs.append(dict(first=b["path"], second=a["path"], kind=kind, distance=distance))
                parent[root(i)] = root(j)
    for i, row in enumerate(rows):
        row["group"] = root(i)
    return pairs


def split(rows):
    """Keep mixed-label groups in train. Find the closest available 20% per class."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    rng = random.Random(SEED)
    validation = set()
    for label in CLASSES:
        eligible = [g for g, items in groups.items() if all(r["label"] == label for r in items)]
        rng.shuffle(eligible)
        choices = {0: ()}
        for g in eligible:
            for n, subset in list(choices.items()):
                choices.setdefault(n + len(groups[g]), subset + (g,))
        target = sum(r["label"] == label for r in rows) / 5
        validation.update(choices[min(choices, key=lambda n: abs(n - target))])
    for row in rows:
        row["split"] = "validation" if row["group"] in validation else "train"
    assert all(len({r["split"] for r in items}) == 1 for items in groups.values())


def visuals(out, rows):
    """Show nine brightness quantiles per class and comparable RGB/brightness scales."""
    chart = Image.new("RGB", (800, 310), "white")
    draw = ImageDraw.Draw(chart)
    draw.text((20, 14), "Training images | Mean channel intensity and brightness (0-255)", fill="#172838", font_size=20)
    for i, label in enumerate(CLASSES):
        items = sorted((r for r in rows if r["label"] == label), key=lambda r: r["brightness"])
        if not items:
            continue
        grid = Image.new("RGB", (480, 575), "#f4f6f8")
        pen = ImageDraw.Draw(grid)
        pen.text((10, 8), f"{label.title()} | dark to bright", fill="#172838", font_size=20)
        for k, index in enumerate(np.linspace(0, len(items)-1, min(9, len(items)), dtype=int)):
            row = items[index]
            with Image.open(row["path"]) as im:
                tile = ImageOps.contain(ImageOps.exif_transpose(im).convert("RGB"), (152, 146))
            x, y = k % 3 * 160 + 4, k // 3 * 179 + 40
            grid.paste(tile, (x, y))
            pen.text((x, y + 148), Path(row["path"]).stem, fill="#243441")
        grid.save(out / f"grid_{label}.jpg", quality=90)
        y = 70 + i * 47
        draw.text((20, y), f"{label} ({len(items)})", fill="#243441", font_size=16)
        for k, (metric, color) in enumerate(zip(("R", "G", "B", "brightness"),
                                                ("#b64042", "#298158", "#396aa6", "#565e67"))):
            value = np.mean([r[metric] for r in items])
            x = 160 + k * 157
            if i == 0:
                draw.text((x, 44), metric, fill=color, font_size=15)
            draw.rectangle((x, y + 20, x + 130, y + 26), fill="#e7ebee")
            draw.rectangle((x, y + 20, x + 130 * value / 255, y + 26), fill=color)
            draw.text((x, y), f"{value:.1f}", fill="#243441")
    chart.save(out / "class_profile.png")


def main(out):
    train = Path("data/train")
    if {p.name for p in train.iterdir() if p.is_dir()} != set(CLASSES):
        raise ValueError("Expected five official class folders under data/train")
    out.mkdir(parents=True, exist_ok=True)
    rows, errors = [], []
    counts = {}
    for label in CLASSES:
        files = sorted(p for p in (train / label).rglob("*") if p.is_file())
        counts[label] = len(files)
        for path in files:
            try:
                rows.append(inspect(path))
            except (OSError, ValueError, SyntaxError) as exc:
                errors.append(dict(path=path.as_posix(), error=str(exc)))
    table(out / "unreadable.csv", errors, ["path", "error"])
    if not rows:
        raise ValueError("No decodable training images")
    pairs = duplicates(rows)
    split(rows)
    table(out / "images.csv", rows, list(rows[0]))
    table(out / "duplicate_pairs.csv", pairs, ["first", "second", "kind", "distance"])
    fields = ["path", "label", "split", "group"]
    table(out / "split.csv", [{k: r[k] for k in fields} for r in rows], fields)
    visuals(out, rows)
    summary = dict(files=counts, readable=len(rows), unreadable=len(errors),
                   dimensions=Counter(f"{r['width']}x{r['height']}" for r in rows),
                   modes=Counter(r["mode"] for r in rows), duplicate_pairs=Counter(p["kind"] for p in pairs),
                   seed=SEED, near_threshold=THRESHOLD, classes={})
    for label in CLASSES:
        items = [r for r in rows if r["label"] == label]
        stats = {key: round(float(np.mean([r[key] for r in items])), 2)
                 for key in ("R", "G", "B", "brightness", "contrast") if items}
        summary["classes"][label] = dict(split=Counter(r["split"] for r in items), means=stats,
            brightness_p10_p90=np.percentile([r["brightness"] for r in items], [10, 90]).round(1).tolist() if items else [])
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("eda_results"))
    main(parser.parse_args().output)
