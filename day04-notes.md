# Day 4 — Labeling and detector training

> Assignment status: the earlier 22-frame MOT17 run was a workflow pilot. The internship checklist also requires personally labeling 50 retail-related images and training for about 50 epochs while tracking loss and mAP. See `day04-learning-plan.md`; those assignment steps are still in progress.

## Goal

Convert object boxes into YOLO format, fine-tune a pretrained detector, read its validation metrics, and export the checkpoint to ONNX.

## Dataset used

The exercise reuses the 22 sampled MOT17-02-FRCNN images and `gt/gt.txt` downloaded for Day 3. It includes only MOT rows with `mark=1` and pedestrian class `1`. Labels are converted from MOT's one-based top-left `x,y,w,h` boxes to YOLO's normalized `class x_center y_center width height` format. YOLO class `0` means `person` in this one-class dataset.

The script holds out every fifth sampled frame for validation. Frames are from one camera and nearby times, and the total is tiny. This demonstrates the pipeline only; its validation score is not a reliable estimate of performance on a different camera or store.

## Run

```powershell
python day04_train.py prepare
python day04_train.py train
python day04_train.py export
```

Training uses `yolo11n.pt`, 3 epochs, image size 640, batch size 4, CPU, and seed 42. Check the printed run path and inspect `results.csv`, the confusion matrix and prediction plots under `outputs/day04/runs/train/`. Best weights should be saved at `outputs/day04/runs/train/weights/best.pt`; ONNX export should sit beside the checkpoint.

## Labeling review notes

- A YOLO detection row has five values: integer class ID, normalized center x, normalized center y, normalized width and normalized height.
- Coordinates are fractions of image width/height, so they lie between 0 and 1. Class IDs must match the order in the dataset YAML.
- Empty label files represent images with no target objects. Every image needs a corresponding label file, including negative images.
- Check boxes on small, partially occluded and image-edge people. A consistent inclusion rule matters: loose or missing boxes teach the model conflicting boundaries.
- Split by camera or recording session for a realistic validation test. Randomly dividing adjacent video frames can leak almost identical scenes into train and validation.
- Review the data and label plots before training. Training can complete successfully while labels are wrong.

## Results to record

| Run | Images | Epochs | Precision | Recall | mAP50 | mAP50-95 | ONNX |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| MOT17 tiny sample | 17 train + 5 val | 3 | 0.515 | 0.345 | 0.393 | 0.198 | exported successfully |

The epoch rows in `outputs/day04/runs/train/results.csv` reported the same detection scores at each of three epochs. The best checkpoint is `outputs/day04/runs/train/weights/best.pt` (about 5.5 MB). ONNX 1.24.0 and its dependencies were installed into the workspace-local `outputs/day04/python-packages/` folder, then export succeeded. The ONNX file is `outputs/day04/runs/train/weights/best.onnx` (about 10.1 MB). The ONNX checker passed; its input is `[1, 3, 640, 640]` and output is `[1, 5, 8400]`.

## One annotation example

`outputs/day04/label_example.jpg` shows one ground-truth box on frame 000001. The raw MOT row starts `1,2,1338,418,167,379,1,1`: frame 1, track ID 2, top-left x/y, width/height, valid mark, pedestrian class. The frame is 1920×1080. Subtract 1 from x and y for zero-based pixel corners: `(1337,417)` to `(1504,796)`. YOLO class 0 and normalized center/size are approximately:

```text
0 0.739844 0.561574 0.086979 0.350926
```

The center is `(x1 + x2) / 2`, `(y1 + y2) / 2`; width and height are divided by 1920 and 1080. YOLO stores centers and sizes rather than pixel corner coordinates so labels remain valid when images are resized.

The prediction preview `outputs/day04/runs/train/val_batch0_pred.jpg` has many low-confidence or overlapping boxes. That visual error agrees with the low recall and mAP. Three epochs on 17 training images are only enough to demonstrate the workflow, not to train a useful detector.

Use the final epoch or best checkpoint metrics printed by Ultralytics. Record the exact output path and any warnings. Note that the tiny, temporally related validation sample cannot support a production claim.

## Explain without notes

1. Why does YOLO normalize box coordinates?
2. Why can adjacent video frames make validation look better than deployment performance?
3. What does mAP summarize, and why should it be read alongside precision and recall?
4. What does ONNX export produce, and what still needs to be checked in the runtime that will deploy it?
