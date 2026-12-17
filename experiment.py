"""在 ExDark 的完整验证、测试划分上评估 Gamma 提亮对汽车检测的影响。"""
import argparse
import csv
import hashlib
import json
import platform
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

DATA = Path(r"D:\LowLightEnhancement\05_Datasets\DASA_Net\ExDark")
WEIGHTS = Path(r"D:\LowLightEnhancement\06_Code\01_外部代码\DGFF-main\weights\yolov8n.pt")
GAMMAS = (1.0, 0.7, 0.5, 0.35)
THRESHOLDS = (0.25, 0.10, 0.40)
TABLES = {g: np.rint(255 * (np.arange(256) / 255) ** g).astype(np.uint8) for g in GAMMAS}


def samples(root):
    images = {p.name: p for p in (root / "ExDark").glob("*/*") if p.is_file()}
    splits = {"2": [], "3": []}
    names = set()
    for line in (root / "imageclasslist.txt").read_text().splitlines()[1:]:
        name, _, light, _, split = line.split()
        if name in names:
            raise ValueError(f"Duplicate image: {name}")
        names.add(name)
        if split in splits:
            path = images[name]
            label = root / "ExDark_Annno" / path.parent.name / (name + ".txt")
            splits[split].append((path, label, light))
    return splits


def read_sample(item):
    path, label, light = item
    im = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if im is None:
        raise ValueError(f"Cannot decode {path}")
    gt = []
    for line in label.read_text().splitlines()[1:]:
        fields = line.split()
        if fields and fields[0].lower() == "car":
            x, y, w, h = map(float, fields[1:5])
            if min(w, h) <= 0:
                raise ValueError(f"Invalid car box: {label}")
            gt.append([x, y, x + w, y + h])
    return im, {"name": path.name, "folder": path.parent.name, "light": int(light), "gt": gt}


def match(boxes, gt):
    """返回每个预测对应的标注索引。-1 表示未匹配。框格式为 xyxy。"""
    free = set(range(len(gt)))
    indices = []
    for x1, y1, x2, y2, score in boxes:
        best, best_iou = -1, 0.0
        for i in sorted(free):
            a, b, c, d = gt[i]
            intersection = max(0, min(x2, c) - max(x1, a)) * max(0, min(y2, d) - max(y1, b))
            union = (x2 - x1) * (y2 - y1) + (c - a) * (d - b) - intersection
            iou = intersection / union
            if iou >= 0.5 and iou > best_iou:
                best, best_iou = i, iou
        if best >= 0:
            free.remove(best)
        indices.append(best)
    return indices


def counts(record, gamma, threshold):
    preds = record["pred"][str(gamma)]
    matched = [p[5] for p in preds if p[4] >= threshold and p[5] >= 0]
    tp = len(matched)
    fp = sum(p[4] >= threshold for p in preds) - tp
    return tp, fp, len(record["gt"]) - tp


def metrics(total):
    tp, fp, fn = total
    return {"TP": int(tp), "FP": int(fp), "FN": int(fn),
            "precision": float(tp / max(tp + fp, 1)), "recall": float(tp / max(tp + fn, 1)),
            "F1": float(2 * tp / max(2 * tp + fp + fn, 1))}


def infer(model, items, gammas, split, output, device):
    records = []
    part = output / (split + ".jsonl.part")
    with ThreadPoolExecutor(max_workers=4) as pool, part.open("w", encoding="utf-8") as stream:
        for start in range(0, len(items), 8):
            batch = list(pool.map(read_sample, items[start:start + 8]))
            for _, row in batch:
                row["pred"] = {}
            for gamma in gammas:
                inputs = [cv2.LUT(im, TABLES[gamma]) for im, _ in batch]
                results = model.predict(inputs, imgsz=640, rect=False, device=device, classes=[2],
                                        conf=0.099, iou=0.7, max_det=300, verbose=False)
                for (_, row), result in zip(batch, results, strict=True):
                    boxes = result.boxes.data[:, :5].cpu().tolist()
                    boxes.sort(key=lambda p: -p[4])
                    links = match(boxes, row["gt"])
                    row["pred"][str(gamma)] = [box + [idx] for box, idx in zip(boxes, links)]
            for _, row in batch:
                stream.write(json.dumps(row) + "\n")
                records.append(row)
            if len(records) % 400 == 0 or len(records) == len(items):
                print(split, len(records), "/", len(items), flush=True)
    part.replace(output / (split + ".jsonl"))
    return records


def evaluate(rows, gammas, split):
    results = []
    for t in THRESHOLDS:
        for gamma in gammas:
            total = np.sum([counts(r, gamma, t) for r in rows], axis=0)
            results.append({"split": split, "images": len(rows), "gamma": gamma,
                            "threshold": t, **metrics(total)})
    return results


def paired_test(rows, selected):
    # 同一批图像索引同时用于原图和提亮组，保留每张图内目标之间的关联。
    pairs = np.array([[counts(row, g, 0.25) for g in (1.0, selected)] for row in rows])
    rng = np.random.default_rng(20261216)
    changes = []
    for _ in range(2000):
        raw, enhanced = pairs[rng.integers(len(rows), size=len(rows))].sum(axis=0)
        changes.append(metrics(enhanced)["F1"] - metrics(raw)["F1"])
    gained = lost = 0
    for row in rows:
        before, after = [{p[5] for p in row["pred"][str(g)] if p[4] >= 0.25 and p[5] >= 0}
                         for g in (1.0, selected)]
        gained += len(after - before)
        lost += len(before - after)
    return {"gained": gained, "lost": lost, "delta_F1_95pct": np.quantile(changes, [0.025, 0.975]).tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    args = parser.parse_args()
    if not args.weights.is_file():
        raise FileNotFoundError(args.weights)
    from ultralytics import YOLO, __version__
    model = YOLO(args.weights)
    if model.names[2] != "car":
        raise ValueError("Expected class 2 to be car")
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    splits = samples(args.data)
    info = {"python": platform.python_version(), "torch": torch.__version__, "opencv": cv2.__version__,
            "numpy": np.__version__, "ultralytics": __version__, "device": args.device,
            "hardware": torch.cuda.get_device_name(int(args.device)) if args.device.isdigit() else "CPU",
            "weights_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest()}
    val = infer(model, splits["2"], GAMMAS, "val", out, args.device)
    summary = evaluate(val, GAMMAS, "val")
    candidates = [s for s in summary if s["threshold"] == 0.25 and s["gamma"] < 1]
    selected = max(candidates, key=lambda s: (s["F1"], s["gamma"]))["gamma"]
    info["selected_gamma"] = selected
    print("validation", summary[:4], flush=True)
    (out / "selection.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    test = infer(model, splits["3"], (1.0, selected), "test", out, args.device)
    summary.extend(evaluate(test, (1.0, selected), "test"))
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)
    paired = paired_test(test, selected)
    (out / "paired.json").write_text(json.dumps(paired, indent=2), encoding="utf-8")
    print(summary[-6:-4], paired)


if __name__ == "__main__":
    main()
