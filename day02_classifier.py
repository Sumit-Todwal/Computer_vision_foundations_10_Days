"""Day 2: prepare handwritten 0/1 images, fine-tune YOLO and evaluate."""
import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "outputs" / "day02"
DATA = ROOT / "digits01"
WEIGHTS = ROOT / "run" / "weights" / "best.pt"


def prepare():
    from PIL import Image
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split

    digits = load_digits()
    indices = [i for i, label in enumerate(digits.target) if label in (0, 1)]
    train, test = train_test_split(indices, test_size=0.2, random_state=42,
                                   stratify=digits.target[indices])
    train, val = train_test_split(train, test_size=0.2, random_state=42,
                                  stratify=digits.target[train])
    for split in ("train", "val", "test"):
        for label in ("0", "1"):
            (DATA / split / label).mkdir(parents=True, exist_ok=True)
    for split, selected in (("train", train), ("val", val), ("test", test)):
        for i in selected:
            label = str(digits.target[i])
            pixels = (digits.images[i] * (255 / 16)).astype('uint8')
            image = Image.fromarray(pixels).convert("RGB").resize((64, 64))
            image.save(DATA / split / label / f"{i:05d}.png")
    print(f"Prepared dataset at {DATA}")


def train_model():
    from ultralytics import YOLO

    if not (DATA / "train").exists():
        raise SystemExit("Run prepare first.")
    ROOT.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(ROOT / "yolo11n-cls.pt"))
    model.train(data=str(DATA), epochs=3, imgsz=64, batch=16, device="cpu",
                workers=0, project=str(ROOT), name="run", exist_ok=True,
                plots=True, seed=42)
    print(f"Best weights: {WEIGHTS}")


def evaluate(folder, weights):
    from ultralytics import YOLO

    if not weights.is_file():
        raise SystemExit(f"Weights not found: {weights}. Run train first.")
    model = YOLO(str(weights))
    print("Class mapping:", model.names)
    rows = []
    for label in ("0", "1"):
        for path in sorted((folder / label).glob("*")):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue
            result = model.predict(str(path), imgsz=64, device="cpu", verbose=False)[0]
            predicted = result.names[int(result.probs.top1)]
            rows.append((str(path), label, predicted, float(result.probs.top1conf)))
    if not rows:
        raise SystemExit(f"No images found in {folder}/0 or {folder}/1.")
    correct = sum(truth == prediction for _, truth, prediction, _ in rows)
    ROOT.mkdir(parents=True, exist_ok=True)
    report = ROOT / f"{folder.name}_predictions.csv"
    with report.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "truth", "prediction", "confidence"])
        writer.writerows(rows)
    print(f"Accuracy: {correct}/{len(rows)} = {correct / len(rows):.1%}")
    print(f"Predictions: {report}")


def photo_predictions(folder):
    from ultralytics import YOLO

    model = YOLO(str(ROOT / "yolo11n-cls.pt"))
    paths = [p for p in sorted(folder.glob("*"))
             if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}][:20]
    for path in paths:
        result = model.predict(str(path), device="cpu", verbose=False)[0]
        print(path.name, result.names[int(result.probs.top1)],
              f"confidence={float(result.probs.top1conf):.2f}")
    if not paths:
        print(f"Add photos to {folder} first.")


def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ultralytics import YOLO

    model = YOLO(str(WEIGHTS))
    scores = {}
    for split in ("train", "val"):
        metrics = model.val(data=str(DATA), split=split, imgsz=64, batch=16,
                            device="cpu", workers=0, verbose=False,
                            project=str(ROOT), name=f"evaluate_{split}", exist_ok=True)
        scores[split] = float(metrics.top1)
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(["Training", "Validation"], [scores["train"], scores["val"]],
                  color=["steelblue", "seagreen"])
    ax.bar_label(bars, labels=[f"{v:.1%}" for v in scores.values()], padding=3)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Top-1 accuracy")
    ax.set_title("Best checkpoint accuracy")
    fig.tight_layout()
    fig.savefig(ROOT / "train_val_accuracy.png", dpi=150)
    plt.close(fig)
    print(f"Training: {scores['train']:.1%}, validation: {scores['val']:.1%}")
    print(f"Plot: {ROOT / 'train_val_accuracy.png'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "train", "test", "external", "photos", "report"])
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "train":
        train_model()
    elif args.action == "test":
        evaluate(DATA / "test", WEIGHTS)
    elif args.action == "external":
        evaluate(ROOT / "external", WEIGHTS)
    elif args.action == "report":
        report()
    else:
        photo_predictions(ROOT / "photos")


if __name__ == "__main__":
    main()
