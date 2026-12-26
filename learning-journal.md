# Learning journal

## Day 1 — Images and video

### Before running

- What is the shape of an OpenCV image array?
- What do I expect to change when I sample at 5 fps instead of 30 fps?

### Experiment record

| Source | Source fps | Target fps | Observation |
| --- | --- | --- | --- |
| Demo | | 30 | |
| Demo | | 10 | |
| Demo | | 5 | |

### Explain without notes

- Why does a distant person become harder to see after resizing?
- What might break if a pipeline reads only every fifth frame?
- What did I find confusing, and how would I test it?

## Later days

For each day, record the goal, settings, results, errors, explanation and next question.

## Day 4 — Labeling and detector training

- **Goal:** Convert pedestrian boxes from MOT17 into YOLO format, fine-tune YOLO11n, inspect validation metrics and export ONNX.
- **Data:** 22 sampled MOT17-02-FRCNN frames from Day 3. Used `mark=1`, class `1` pedestrian GT boxes. Split 17 train / 5 validation by assigning every fifth sampled frame to validation.
- **Settings:** YOLO11n pretrained weights, 3 epochs, image size 640, batch 4, CPU, seed 42. Run output: `outputs/day04/runs/train/`.
- **Validation:** precision 0.515, recall 0.345, mAP50 0.393, mAP50-95 0.198; 151 GT objects across 5 validation frames. Scores were unchanged across epochs. Best weights: `outputs/day04/runs/train/weights/best.pt`.
- **Export:** Installed ONNX 1.24.0 and dependencies to `outputs/day04/python-packages/`; exported `outputs/day04/runs/train/weights/best.onnx` successfully (10.1 MB). ONNX checker passed. The PyTorch checkpoint is about 5.5 MB.
- **Reflection:** MOT top-left pixel boxes were converted to normalized YOLO center/width/height fractions. The inspected validation prediction image contains many overlapping or low-confidence boxes, matching its low recall and mAP. The tiny validation sample is not a meaningful deployment estimate. Since frames share one camera and sequence, a future evaluation should use a separate sequence or camera and more labels.
- **Next question:** How much does a camera-held-out validation score change after labeling more examples, including small and occluded people?
