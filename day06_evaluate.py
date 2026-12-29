"""Evaluate the Day 6 BoT-SORT files against the Day 5 MOT17 ground truth."""

from pathlib import Path

import trackeval


ROOT = Path(__file__).resolve().parent
SEQUENCES = ["MOT17-02-FRCNN", "MOT17-04-FRCNN", "MOT17-05-FRCNN"]


def main() -> None:
    evaluator = trackeval.Evaluator(
        {
            "PRINT_RESULTS": True,
            "PRINT_ONLY_COMBINED": False,
            "PRINT_CONFIG": False,
            "TIME_PROGRESS": False,
            "OUTPUT_SUMMARY": True,
            "OUTPUT_DETAILED": True,
            "PLOT_CURVES": False,
        }
    )
    dataset = trackeval.datasets.MotChallenge2DBox(
        {
            "GT_FOLDER": str(ROOT / "datasets" / "mot17" / "train"),
            "TRACKERS_FOLDER": str(ROOT / "outputs" / "day06"),
            "OUTPUT_FOLDER": str(ROOT / "outputs" / "day06" / "evaluation"),
            "TRACKERS_TO_EVAL": ["botsort_motion", "botsort_reid"],
            "TRACKER_DISPLAY_NAMES": ["BoT-SORT, ReID off", "BoT-SORT, ReID on"],
            "BENCHMARK": "MOT17",
            "SPLIT_TO_EVAL": "train",
            "SKIP_SPLIT_FOL": True,
            "SEQ_INFO": {sequence: None for sequence in SEQUENCES},
            "PRINT_CONFIG": False,
        }
    )
    evaluator.evaluate([dataset], [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()])


if __name__ == "__main__":
    main()
