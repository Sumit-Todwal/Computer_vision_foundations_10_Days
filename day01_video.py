"""Day 1 baseline: inspect, sample and crop a video with OpenCV."""

import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np


def make_demo(path: Path) -> None:
    """Create a deterministic 30 fps clip for practicing without footage."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (640, 360))
    if not writer.isOpened():
        raise RuntimeError("Could not open the demo video writer.")
    try:
        for index in range(90):
            frame = np.full((360, 640, 3), 35, dtype=np.uint8)
            x = 30 + 6 * index
            cv2.circle(frame, (x, 180), 18, (40, 210, 250), -1)
            cv2.putText(frame, f"Frame {index}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (255, 255, 255), 2)
            writer.write(frame)
    finally:
        writer.release()


def crop_frame(frame: np.ndarray) -> np.ndarray:
    """Return the central half of the image in each dimension."""
    height, width = frame.shape[:2]
    return frame[height // 4: 3 * height // 4, width // 4: 3 * width // 4]


def sample_video(source: Path, output: Path, target_fps: float) -> None:
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {source}")
    writer = None
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            raise RuntimeError("Source fps is unavailable. Use a video file with fps metadata.")
        actual_fps = min(target_fps, fps)
        print(f"Source {capture.get(cv2.CAP_PROP_FRAME_WIDTH):.0f} x "
              f"{capture.get(cv2.CAP_PROP_FRAME_HEIGHT):.0f}, {fps:.2f} fps")
        frame_index = 0
        saved = 0
        read_seconds = 0.0
        while True:
            start = perf_counter()
            ok, frame = capture.read()
            read_seconds += perf_counter() - start
            if not ok:
                break
            # Sample at regular times using the source frame index and fps.
            if frame_index / fps + 1e-9 >= saved / actual_fps:
                cropped = crop_frame(frame)
                marked = frame.copy()
                h, w = frame.shape[:2]
                cv2.rectangle(marked, (w // 4, h // 4), (3 * w // 4, 3 * h // 4), (0, 255, 0), 2)
                cv2.line(marked, (0, h // 2), (w - 1, h // 2), (255, 0, 0), 1)
                cv2.putText(marked, f"Frame {frame_index}", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                if writer is None:
                    writer = cv2.VideoWriter(str(output / "sampled.avi"),
                                             cv2.VideoWriter_fourcc(*"MJPG"), actual_fps, (w, h))
                    if not writer.isOpened():
                        raise RuntimeError("Cannot open output video writer.")
                writer.write(marked)
                if not cv2.imwrite(str(output / f"crop_{saved:05d}.png"), cropped):
                    raise RuntimeError("Could not save crop image.")
                saved += 1
            frame_index += 1
        print(f"Read {frame_index} frames, saved {saved} at up to {actual_fps:.2f} fps")
        if frame_index:
            print(f"Mean read time {1000 * read_seconds / frame_index:.2f} ms")
    finally:
        capture.release()
        if writer is not None:
            writer.release()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="generate a synthetic clip")
    source.add_argument("--video", type=Path, help="local video file")
    parser.add_argument("--fps", type=float, default=10)
    parser.add_argument("--output", type=Path, default=Path("outputs/day01"))
    args = parser.parse_args()
    if not np.isfinite(args.fps) or args.fps <= 0:
        parser.error("--fps must be positive and finite")
    args.output.mkdir(parents=True, exist_ok=True)
    video = args.video
    if args.demo:
        video = args.output / "demo.avi"
        make_demo(video)
    sample_video(video, args.output, args.fps)


if __name__ == "__main__":
    main()
