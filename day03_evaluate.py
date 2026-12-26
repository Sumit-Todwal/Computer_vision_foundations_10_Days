"""Small MOT17 detection evaluation. Run: python day03_evaluate.py prepare|run"""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parent / "outputs/day03/mot17"
BASE = "https://huggingface.co/datasets/Lekim89/MOT17/resolve/main/train/MOT17-02-FRCNN"
FRAMES = list(range(1, 590, 28))


def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    files = ["gt/gt.txt"] + [f"img1/{n:06d}.jpg" for n in FRAMES]

    def download(name):
        dest = ROOT / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists() or dest.stat().st_size == 0:
            urlretrieve(f"{BASE}/{name}?download=true", dest)
        return name

    with ThreadPoolExecutor(max_workers=6) as pool:
        for name in pool.map(download, files):
            print("Ready:", name, flush=True)


def overlap(a, b, ioa=False):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    denom = area_a if ioa else area_a + area_b - inter
    return inter / denom if denom else 0


def run(only=None):
    import cv2 as cv
    from ultralytics import YOLO

    gt = {}
    with (ROOT / "gt/gt.txt").open() as f:
        for row in csv.reader(f):
            if not row:
                continue
            n, _, x, y, w, h, mark, cls, *_ = map(float, row)
            box = (x - 1, y - 1, x - 1 + w, y - 1 + h)
            gt.setdefault(int(n), []).append((box, int(mark) == 1 and int(cls) == 1))

    model = YOLO("yolo11n.pt")
    output = ROOT / "evaluation"
    output.mkdir(exist_ok=True)
    metrics_path = output / "metrics.csv"
    summary = []
    if only and metrics_path.exists():
        with metrics_path.open(newline="") as f:
            summary = [tuple(r.values()) for r in csv.DictReader(f)]
        summary = [r for r in summary if tuple(map(float, r[:3])) != tuple(map(float, only))]
    for size in (640, 1280):
        for conf in (0.25, 0.40, 0.60):
            for nms in (0.45, 0.70):
                if only and (size, conf, nms) != tuple(map(float, only)):
                    continue
                tp = fp = fn = 0
                inference = 0.0
                folder = output / f"size{size}_conf{conf}_nms{nms}"
                folder.mkdir(exist_ok=True)
                saved = {"miss": 0, "false": 0}
                for n in FRAMES:
                    image = cv.imread(str(ROOT / f"img1/{n:06d}.jpg"))
                    if image is None:
                        raise ValueError(f"Cannot read frame {n}; run prepare again.")
                    result = model.predict(image, imgsz=size, conf=conf, iou=nms,
                                           classes=[0], device="cpu", verbose=False)[0]
                    inference += result.speed["inference"]
                    truth = [box for box, valid in gt.get(n, []) if valid]
                    ignored = [box for box, valid in gt.get(n, []) if not valid]
                    matched = set()
                    boxes = sorted(result.boxes, key=lambda b: float(b.conf[0]), reverse=True)

                    def save_example(kind, box):
                        if saved[kind] >= 20:
                            return
                        h, w = image.shape[:2]
                        x1, y1, x2, y2 = map(int, box)
                        crop = image[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
                        if crop.size:
                            cv.imwrite(str(folder / f"{kind}_{n:06d}_{saved[kind]:02d}.jpg"), crop)
                            saved[kind] += 1

                    for detection in boxes:
                        box = tuple(detection.xyxy[0].tolist())
                        candidates = [(overlap(box, t), i) for i, t in enumerate(truth) if i not in matched]
                        score, index = max(candidates, default=(0, -1))
                        if score >= 0.5:
                            tp += 1
                            matched.add(index)
                        elif any(overlap(box, t, ioa=True) >= 0.5 for t in ignored):
                            continue
                        else:
                            fp += 1
                            save_example("false", box)
                    for i, box in enumerate(truth):
                        if i not in matched:
                            fn += 1
                            save_example("miss", box)
                precision = tp / (tp + fp) if tp + fp else 0
                recall = tp / (tp + fn) if tp + fn else 0
                ms = inference / len(FRAMES)
                row = (size, conf, nms, len(FRAMES), tp, fp, fn, round(precision, 4), round(recall, 4), round(ms, 2), round(1000 / ms, 2))
                summary.append(row)
                print(row, flush=True)
                with (output / "metrics.csv").open("w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["size", "conf", "nms", "frames", "TP", "FP", "FN", "precision", "recall", "inference_ms", "inference_fps"])
                    writer.writerows(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "run"])
    parser.add_argument("--only", nargs=3, type=float, metavar=("SIZE", "CONF", "NMS"))
    args = parser.parse_args()
    prepare() if args.action == "prepare" else run(args.only)
