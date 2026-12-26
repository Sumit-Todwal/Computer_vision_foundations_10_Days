"""Day 4: convert the sampled MOT17 labels, fine-tune YOLO, and export ONNX.

Run: python day04_train.py prepare|train|export
The prepare step uses only the 22 MOT17 frames downloaded for Day 3.
"""
import argparse
import csv
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "outputs" / "day03" / "mot17"
DATA = ROOT / "outputs" / "day04" / "mot17_people"
RUNS = ROOT / "outputs" / "day04" / "runs"
WEIGHTS = RUNS / "train" / "weights" / "best.pt"
FRAMES = list(range(1, 590, 28))


def yolo_box(x, y, w, h, image_w, image_h):
    """Convert MOT's 1-based top-left xywh box to normalized YOLO xywh."""
    x0 = max(0.0, x - 1.0)
    y0 = max(0.0, y - 1.0)
    x1 = min(float(image_w), x0 + w)
    y1 = min(float(image_h), y0 + h)
    bw, bh = x1 - x0, y1 - y0
    if bw <= 0 or bh <= 0:
        return None
    return ((x0 + x1) / (2 * image_w), (y0 + y1) / (2 * image_h),
            bw / image_w, bh / image_h)


def prepare():
    import cv2

    gt_path = SOURCE / "gt" / "gt.txt"
    if not gt_path.is_file():
        raise SystemExit("Day 3 MOT17 files are missing. Run day03_evaluate.py prepare first.")
    annotations = {}
    with gt_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.reader(handle):
            if not row:
                continue
            frame, _, x, y, w, h, mark, cls, *_ = map(float, row)
            # MOT17 class 1 is pedestrian; mark 1 is an unambiguous GT box.
            if int(mark) == 1 and int(cls) == 1:
                annotations.setdefault(int(frame), []).append((x, y, w, h))

    # Keep whole frames together. Every fifth sample is validation; this small
    # temporal sample is for workflow practice, not a robust generalization test.
    for split in ("train", "val"):
        (DATA / "images" / split).mkdir(parents=True, exist_ok=True)
        (DATA / "labels" / split).mkdir(parents=True, exist_ok=True)

    for index, frame_no in enumerate(FRAMES):
        src = SOURCE / "img1" / f"{frame_no:06d}.jpg"
        image = cv2.imread(str(src))
        if image is None:
            raise SystemExit(f"Missing or unreadable frame: {src}")
        height, width = image.shape[:2]
        split = "val" if index % 5 == 0 else "train"
        dst = DATA / "images" / split / src.name
        shutil.copy2(src, dst)
        lines = []
        for box in annotations.get(frame_no, []):
            normalized = yolo_box(*box, width, height)
            if normalized:
                lines.append("0 " + " ".join(f"{v:.6f}" for v in normalized))
        label_path = DATA / "labels" / split / f"{src.stem}.txt"
        label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    yaml = DATA / "dataset.yaml"
    yaml.write_text(
        f"path: {DATA.as_posix()}\ntrain: images/train\nval: images/val\n"
        "names:\n  0: person\n", encoding="utf-8")
    print(f"Prepared {len(FRAMES)} frames at {DATA}")
    print("Class 0: person; MOT boxes with mark=1 and class=1 were converted.")
    print("Validation split: every fifth sampled frame (small, temporally related sample).")


def train():
    from ultralytics import YOLO

    if not (DATA / "dataset.yaml").is_file():
        raise SystemExit("Run prepare first.")
    model = YOLO(str(ROOT / "yolo11n.pt"))
    model.train(data=str(DATA / "dataset.yaml"), epochs=3, imgsz=640,
                batch=4, device="cpu", workers=0, project=str(RUNS),
                name="train", exist_ok=True, seed=42, plots=True)
    print(f"Best checkpoint: {WEIGHTS}")


def export():
    from ultralytics import YOLO

    if not WEIGHTS.is_file():
        raise SystemExit("Best weights are missing. Run train first.")
    local_packages = ROOT / "outputs" / "day04" / "python-packages"
    if local_packages.is_dir():
        sys.path.insert(0, str(local_packages))
    model = YOLO(str(WEIGHTS))
    try:
        result = model.export(format="onnx", imgsz=640, dynamic=False, simplify=False)
    except ModuleNotFoundError as exc:
        if exc.name == "onnx":
            raise SystemExit("ONNX export needs the 'onnx' package. Install it in this Python environment, then rerun export.") from exc
        raise
    print(f"ONNX export: {result}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "train", "export"))
    args = parser.parse_args()
    {"prepare": prepare, "train": train, "export": export}[args.action]()
