# Day 4 — Assignment checklist and learning log

This follows the Day 4 checklist in the internship plan. The earlier MOT17 run is a format/training pilot; it does not replace the 50-image labeling exercise below.

## Reading and concepts

- [ ] Read [Ultralytics model training](https://docs.ultralytics.com/modes/train/): dataset config, pretrained model, epochs, batch, image size, outputs.
- [ ] Read [Ultralytics training tips](https://docs.ultralytics.com/guides/model-training-tips): data coverage, label quality, class balance, augmentation, early stopping.
- [ ] Skim [Ultralytics ONNX export](https://docs.ultralytics.com/modes/export): export arguments, fixed/dynamic input size, deployment validation.
- [ ] Explain: YOLO txt versus COCO JSON; class IDs; box coordinates; class imbalance; augmentation; training and validation loss; mAP; fine-tuning versus data/threshold changes.

## Dataset and labeling

Candidate: [Candy shelves — CCTV with human](https://universe.roboflow.com/kitakorn-homsud/candy-shelves-cctv-with-human), 77 images, CC BY 4.0. It has human, monitor, counter and POS labels. Start with the human class to keep the experiment focused. Confirm the dataset and license in the UI before using it.

- [ ] Create/import the project in Roboflow or CVAT.
- [ ] Select 50 images and personally draw/review every human box. Keep a consistent rule for partial occlusion and image-edge people.
- [ ] Record labeling time for each image and any ambiguous cases below.
- [ ] Check class counts and split by source/sequence so near-duplicate frames do not cross train and validation.
- [ ] Export in YOLO format; keep the class list and dataset YAML with the files.

| Image/file | Time (min) | Human boxes | Ambiguity or correction |
| --- | ---: | ---: | --- |

## Train, inspect and export

- [ ] Fine-tune a small pretrained YOLO detector for up to 50 epochs (early stopping may finish sooner if validation stops improving).
- [ ] Record per-epoch train/validation loss and mAP from `results.csv`; inspect `results.svg`, `labels.jpg`, and validation prediction images.
- [ ] Export `best.pt` to ONNX and validate the exported model in the target runtime if available.

| Dataset/version | Train/val images | Epochs reached | Precision | Recall | mAP50 | mAP50-95 | ONNX path | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |

## Check yourself

1. How many labeled images can start a new class working, and why does the answer depend on the problem?
2. What does rising validation loss with falling training loss suggest?
3. When should we collect more camera-specific labels instead of changing confidence or NMS thresholds?
4. What does ONNX export give us, and what must still be tested after export?
