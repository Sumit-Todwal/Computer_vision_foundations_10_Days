# SourceSoft internship learning workspace

Use the supplied 10-day plan as the schedule. Aim for 3–4 hours daily, including reading, experiments, and a short reflection. Keep client footage and credentials out of this workspace unless your supervisor explicitly approves their use.

## Learning path

| Day | Topic | Evidence to keep |
| --- | --- | --- |
| 1 | Images and video | Sampling and cropping script, frame samples, answers to reflection questions |
| 2 | Neural networks and transfer learning | Classifier, accuracy curves, external test results |
| 3 | Object detection | Threshold and resolution comparison, error crops |
| 4 | Labeling and training | Detector, validation metrics, ONNX export, labeling notes |
| 5 | Tracking | MOT evaluation table and ID-switch explanation |
| 6 | Occlusion and ReID | Comparison with and without appearance matching, annotated failures |
| 7 | Counting | Line and zone counter, measured errors, dwell estimates |
| 8 | Deployment | Stage timings and framework benchmarks on available hardware |
| 9 | System design | One-page store architecture and assumptions |
| 10 | Review | Evidence-based checklist and FlowLinks review agenda |

Day 4 starter commands (after Day 3 has prepared the MOT17 sample):

```powershell
python day04_train.py prepare
python day04_train.py train
python day04_train.py export
```

See `day04-notes.md` for the label format, run settings, results and the ONNX dependency requirement.

## Working routine

1. Read the day's assigned material from the internship plan.
2. Predict what an experiment will show, then run it.
3. Record settings, observations and limitations in `learning-journal.md`.
4. Answer the check-yourself questions from memory. Bring uncertainties to the next mentoring session.

## Day 1 quick start

From PowerShell in this folder, run `python day01_video.py --demo --fps 10`.
This creates a synthetic moving-object video and samples it into `outputs/day01`.
For an approved local video, run `python day01_video.py --video path\to\video.mp4 --fps 10`.
Use `--help` to see options. The default crop uses the central half of each frame.
Try 30, 10 and 5 fps in separate output folders using `--output outputs/day01_10` etc.
Sampling cannot create new frames when the requested rate exceeds the source rate.

OpenCV is required. If it is missing, create a virtual environment with `python -m venv .venv`, then install with `.\.venv\Scripts\python.exe -m pip install opencv-python` and run using `.\.venv\Scripts\python.exe`.

### Your experiments

- Change the crop coordinates in `crop_frame` and explain the image coordinate system.
- Compare the distance moved between samples at 30, 10 and 5 fps. The demo is synthetic, so repeat with an approved human-motion clip when available.
- Explain why resizing a wide 1080p frame to 640 pixels can make distant people hard to detect.
- Predict what happens to tracking if only every fifth frame is processed.

Generated outputs stay in `outputs/`. Continue with Day 2 once you can explain your results. GPU setup can wait until training or deployment needs it.
