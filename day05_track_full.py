from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO
from ultralytics.trackers.utils import matching


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "datasets" / "mot17" / "train"
OUTPUT = ROOT / "outputs" / "day05" / "trackers" / "bytetrack" / "data"
SEQUENCES = [
    "MOT17-02-FRCNN",
    "MOT17-04-FRCNN",
    "MOT17-05-FRCNN",
]


# SciPy fallback for ByteTrack's assignment step when the optional "lap" package
# is unavailable.
def scipy_linear_assignment(cost_matrix, thresh):
    cost = np.asarray(cost_matrix)
    if cost.size == 0:
        return (
            np.empty((0, 2), dtype=int),
            list(range(cost.shape[0])),
            list(range(cost.shape[1])),
        )

    rows, cols = linear_sum_assignment(cost)
    matches = [(r, c) for r, c in zip(rows, cols) if cost[r, c] <= thresh]
    matched_rows = {r for r, _ in matches}
    matched_cols = {c for _, c in matches}

    unmatched_rows = [r for r in range(cost.shape[0]) if r not in matched_rows]
    unmatched_cols = [c for c in range(cost.shape[1]) if c not in matched_cols]

    return np.asarray(matches, dtype=int).reshape(-1, 2), unmatched_rows, unmatched_cols


matching.linear_assignment = scipy_linear_assignment


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    for sequence in SEQUENCES:
        image_dir = DATA / sequence / "img1"
        images = sorted(image_dir.glob("*.jpg"))
        if not images:
            raise FileNotFoundError(f"No JPG frames found in {image_dir}")

        model = YOLO(str(ROOT / "yolo11n.pt"))
        result_file = OUTPUT / f"{sequence}.txt"

        with result_file.open("w", encoding="utf-8") as output:
            for index, image_path in enumerate(images, start=1):
                result = model.track(
                    source=str(image_path),
                    tracker="bytetrack.yaml",
                    persist=True,
                    classes=[0],
                    conf=0.1,
                    imgsz=640,
                    device="cpu",
                    verbose=False,
                )[0]

                boxes = result.boxes
                if boxes.id is None:
                    continue

                xyxy = boxes.xyxy.cpu().numpy()
                ids = boxes.id.int().cpu().numpy()
                scores = boxes.conf.cpu().numpy()

                frame_number = int(image_path.stem)
                for (x1, y1, x2, y2), track_id, score in zip(xyxy, ids, scores):
                    width = x2 - x1
                    height = y2 - y1
                    output.write(
                        f"{frame_number},{track_id},{x1:.2f},{y1:.2f},"
                        f"{width:.2f},{height:.2f},{score:.4f},-1,-1,-1\n"
                    )

                if index % 50 == 0 or index == len(images):
                    print(f"{sequence}: processed {index}/{len(images)} frames")

        print(f"Saved {result_file}")


if __name__ == "__main__":
    main()