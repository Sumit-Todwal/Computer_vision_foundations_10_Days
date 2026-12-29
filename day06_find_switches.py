from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


ROOT = Path(__file__).resolve().parent
SEQ = "MOT17-05-FRCNN"
GT_FILE = ROOT / "datasets" / "mot17" / "train" / SEQ / "gt" / "gt.txt"

TRACKERS = {
    "ReID off": ROOT / "outputs" / "day06" / "botsort_motion" / "data" / f"{SEQ}.txt",
    "ReID on": ROOT / "outputs" / "day06" / "botsort_reid" / "data" / f"{SEQ}.txt",
}

IOU_THRESHOLD = 0.5


def read_mot_file(path):
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        values = [float(value) for value in line.split(",")]
        frame, identity = int(values[0]), int(values[1])
        x, y, width, height = values[2:6]
        rows.setdefault(frame, []).append(
            (identity, np.array([x, y, x + width, y + height]))
        )
    return rows


def iou(box_a, box_b):
    left = max(box_a[0], box_b[0])
    top = max(box_a[1], box_b[1])
    right = min(box_a[2], box_b[2])
    bottom = min(box_a[3], box_b[3])

    intersection = max(0, right - left) * max(0, bottom - top)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def gt_matches(gt_by_frame, tracker_by_frame):
    """Map (frame, ground-truth ID) to its best valid tracker ID."""
    matches = {}
    for frame, gt_rows in gt_by_frame.items():
        tracker_rows = tracker_by_frame.get(frame, [])
        if not gt_rows or not tracker_rows:
            continue

        scores = np.array([
            [iou(gt_box, track_box) for _, track_box in tracker_rows]
            for _, gt_box in gt_rows
        ])
        gt_indices, track_indices = linear_sum_assignment(1.0 - scores)

        for gi, ti in zip(gt_indices, track_indices):
            if scores[gi, ti] >= IOU_THRESHOLD:
                gt_id = gt_rows[gi][0]
                track_id = tracker_rows[ti][0]
                matches[(frame, gt_id)] = track_id
    return matches


def switch_events(matches):
    """Find ID changes for a GT identity across consecutive matched observations."""
    by_gt = {}
    for (frame, gt_id), track_id in matches.items():
        by_gt.setdefault(gt_id, []).append((frame, track_id))

    events = []
    for gt_id, observations in by_gt.items():
        observations.sort()
        previous_frame, previous_track = observations[0]
        for frame, track_id in observations[1:]:
            if track_id != previous_track:
                events.append((frame, gt_id, previous_track, track_id, frame - previous_frame))
            previous_frame, previous_track = frame, track_id

    return sorted(events)


gt = read_mot_file(GT_FILE)
events_by_name = {}

for name, path in TRACKERS.items():
    events = switch_events(gt_matches(gt, read_mot_file(path)))
    events_by_name[name] = events
    print(f"\n{name}: {len(events)} candidate ID changes")
    for frame, gt_id, old_id, new_id, gap in events[:20]:
        print(
            f"  frame {frame}: GT person {gt_id}, "
            f"track {old_id} -> {new_id} (matched-observation gap: {gap} frames)"
        )