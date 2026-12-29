"""Compare Ultralytics BoT-SORT with and without appearance ReID.

Run from the workspace with:
    python day06_reid.py

Optional quick smoke run:
    python day06_reid.py --limit 20

Both runs use the Day 5 detector and inference settings. Results are written in
MOTChallenge format so TrackEval can compare them with the existing Day 5 run.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO
from ultralytics.trackers.utils import matching


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "datasets" / "mot17" / "train"
OUTPUT = ROOT / "outputs" / "day06"
SEQUENCES = ["MOT17-02-FRCNN", "MOT17-04-FRCNN", "MOT17-05-FRCNN"]


def scipy_linear_assignment(cost_matrix, thresh):
    """Use SciPy when Ultralytics' optional `lap` package is unavailable."""
    cost = np.asarray(cost_matrix)
    if cost.size == 0:
        return np.empty((0, 2), dtype=int), list(range(cost.shape[0])), list(range(cost.shape[1]))
    rows, cols = linear_sum_assignment(cost)
    pairs = [(r, c) for r, c in zip(rows, cols) if cost[r, c] <= thresh]
    used_rows = {r for r, _ in pairs}
    used_cols = {c for _, c in pairs}
    return (
        np.asarray(pairs, dtype=int).reshape(-1, 2),
        [r for r in range(cost.shape[0]) if r not in used_rows],
        [c for c in range(cost.shape[1]) if c not in used_cols],
    )


matching.linear_assignment = scipy_linear_assignment


def make_tracker_config(with_reid: bool, path: Path) -> None:
    """Copy installed defaults and change only the ReID switch/model choice."""
    import ultralytics

    source = Path(ultralytics.__file__).parent / "cfg" / "trackers" / "botsort.yaml"
    cfg = yaml.safe_load(source.read_text(encoding="utf-8"))
    cfg["with_reid"] = with_reid
    cfg["model"] = "auto"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


def run_variant(name: str, with_reid: bool, limit: int | None) -> None:
    config_path = OUTPUT / "configs" / f"botsort_{name}.yaml"
    make_tracker_config(with_reid, config_path)
    result_dir = OUTPUT / name / "data"
    result_dir.mkdir(parents=True, exist_ok=True)
    timing_rows = ["sequence,frames,seconds,seconds_per_frame"]

    for sequence in SEQUENCES:
        images = sorted((DATA / sequence / "img1").glob("*.jpg"))
        if limit is not None:
            images = images[:limit]
        if not images:
            raise FileNotFoundError(f"No frames found for {sequence}")

        model = YOLO(str(ROOT / "yolo11n.pt"))
        result_file = result_dir / f"{sequence}.txt"
        started = time.perf_counter()
        with result_file.open("w", encoding="utf-8") as output:
            for index, image_path in enumerate(images, start=1):
                result = model.track(
                    source=str(image_path),
                    tracker=str(config_path),
                    persist=True,
                    classes=[0],
                    conf=0.1,
                    imgsz=640,
                    device="cpu",
                    verbose=False,
                )[0]
                boxes = result.boxes
                if boxes.id is not None:
                    for xyxy, track_id, score in zip(
                        boxes.xyxy.cpu().numpy(),
                        boxes.id.int().cpu().numpy(),
                        boxes.conf.cpu().numpy(),
                    ):
                        x1, y1, x2, y2 = xyxy
                        output.write(
                            f"{int(image_path.stem)},{track_id},{x1:.2f},{y1:.2f},"
                            f"{x2 - x1:.2f},{y2 - y1:.2f},{score:.4f},-1,-1,-1\n"
                        )
                if index % 50 == 0 or index == len(images):
                    print(f"{name} {sequence}: {index}/{len(images)} frames", flush=True)

        elapsed = time.perf_counter() - started
        timing_rows.append(f"{sequence},{len(images)},{elapsed:.2f},{elapsed / len(images):.3f}")
        print(f"Saved {result_file}", flush=True)

    (OUTPUT / name / "timings.csv").write_text("\n".join(timing_rows) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N frames of each sequence")
    parser.add_argument("--variant", choices=["both", "motion", "reid"], default="both")
    args = parser.parse_args()

    variants = {
        "motion": ("botsort_motion", False),
        "reid": ("botsort_reid", True),
    }
    for key, (name, enabled) in variants.items():
        if args.variant in ("both", key):
            run_variant(name, enabled, args.limit)


if __name__ == "__main__":
    main()
