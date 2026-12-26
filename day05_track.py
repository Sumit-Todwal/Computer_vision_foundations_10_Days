"""Visual ByteTrack pilot on the sampled Day 3 MOT17 images.

Run from the workspace:
    python day05_track.py

This is a visual pilot only. The source images are 28 frames apart, so
do not use its results as valid MOT metrics.
"""
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO
from ultralytics.trackers.utils import matching


ROOT = Path(__file__).resolve().parent
IMAGES = ROOT / "outputs" / "day03" / "mot17" / "img1"
OUTPUT = ROOT / "outputs" / "day05" / "pilot"


# Provide ByteTrack's assignment step with SciPy, avoiding the optional lap package.
def scipy_linear_assignment(cost_matrix, thresh):
    cost = np.asarray(cost_matrix)
    if cost.size == 0:
        return np.empty((0, 2), dtype=int), list(range(cost.shape[0])), list(range(cost.shape[1]))

    rows, cols = linear_sum_assignment(cost)
    matches = [(r, c) for r, c in zip(rows, cols) if cost[r, c] <= thresh]
    matched_rows = {r for r, _ in matches}
    matched_cols = {c for _, c in matches}
    unmatched_rows = [r for r in range(cost.shape[0]) if r not in matched_rows]
    unmatched_cols = [c for c in range(cost.shape[1]) if c not in matched_cols]

    return np.asarray(matches, dtype=int).reshape(-1, 2), unmatched_rows, unmatched_cols


matching.linear_assignment = scipy_linear_assignment


def main():
    paths = sorted(IMAGES.glob("*.jpg"))
    if not paths:
        raise SystemExit(f"No images found in {IMAGES}")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(ROOT / "yolo11n.pt"))

    for path in paths:
        result = model.track(
            source=str(path),
            tracker="bytetrack.yaml",
            persist=True,
            classes=[0],
            conf=0.1,
            imgsz=640,
            device="cpu",
            verbose=False,
        )[0]

        saved = cv2.imwrite(str(OUTPUT / path.name), result.plot())
        if not saved:
            raise OSError(f"Could not save annotated image: {path.name}")

        ids = [] if result.boxes.id is None else result.boxes.id.int().cpu().tolist()
        print(f"{path.name}: {len(ids)} tracked boxes; IDs {ids}")

    print(f"Pilot images saved in: {OUTPUT}")


if __name__ == "__main__":
    main()