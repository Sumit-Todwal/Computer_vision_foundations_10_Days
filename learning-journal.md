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

## Day 5 — Tracking

- **Tracker:** Ultralytics ByteTrack with YOLO11n, CPU
- **Sequences:** MOT17-02-FRCNN, MOT17-04-FRCNN, MOT17-05-FRCNN

| Sequence | MOTA | IDF1 | HOTA | ID switches |
| --- | ---: | ---: | ---: | ---: |
| MOT17-02-FRCNN | 20.101 | 34.402 | 32.013 | 18 |
| MOT17-04-FRCNN | 35.425 | 48.242 | 42.234 | 31 |
| MOT17-05-FRCNN | 40.815 | 54.518 | 40.065 | 75 |
| Combined | 32.222 | 45.913 | 39.824 | 124 |

<!-- All the result's Obtained -->

### Reflection

- IDF1 measures identity consistency, while MOTA combines missed detections, false positives, and ID switches. Reading both helps distinguish identity-tracking quality from overall tracking errors.
- MOT17-05-FRCNN had the most ID switches (75). In visual inspection, it appeared blurrier and more crowded, with traffic and cars that may occlude pedestrians. These conditions could make identity matching harder, though the scores alone do not establish the cause.
- MOT17-05-FRCNN had 419 frames and 68 GT identities, compared with 301 frames and 42 GT identities in MOT17-02-FRCNN. Its greater length and number of people may also contribute to having more opportunities for ID switches.

### Day 6 — Occlusion, crowds, and ReID

### Goal
Study how occlusion affects multi-object tracking and compare BoT-SORT with ReID disabled and enabled.

### Experiment
Ran both BoT-SORT variants on MOT17-02-FRCNN, MOT17-04-FRCNN, and MOT17-05-FRCNN using the same YOLO11n detector and inference settings. The only changed setting was `with_reid`.

| Tracker | HOTA | IDF1 | ID switches |
|---|---:|---:|---:|
| BoT-SORT, ReID off | 40.218 | 46.292 | 101 |
| BoT-SORT, ReID on | 39.924 | 46.177 | 126 |

### Findings
On these three MOT17 sequences, enabling ReID increased ID switches by 25 and slightly reduced combined HOTA and IDF1. Results varied by sequence. MOT17-05 had the highest ID-switch count in both runs: 54 with ReID off and 61 with ReID on.

Appearance features can help reconnect a person after a brief occlusion, but they can also lead to incorrect associations when people look similar or detections are small, blurry, or partly hidden. In this experiment, ReID did not improve combined identity tracking.

### Annotated ID-switch examples
- **Frame 51, GT person 2:** A car blocks the person. The tracker changes identity after the occlusion. Likely cause: the occlusion interrupted the association.
- **Frame 65, GT person 14:** The person remains hidden behind a car, then reappears with a new tracker ID. Likely cause: prolonged hiding.
- **Frame 99, GT person 107:** A cyclist and another pedestrian block the person. The person is detected again, but the ReID-off tracker changes ID from 13 to 88. Likely cause: temporary occlusion followed by an association switch.

### Reflection
ReID can provide a useful appearance cue, but it does not guarantee correct identity matching. Crowds increase overlap and occlusion, which makes associations harder. The measured results show that adding ReID can affect detection and identity metrics differently, so results should be checked across multiple sequences.

### Scope
The Day 6 comparison and annotated examples were completed using the three MOT17 sequences listed above.