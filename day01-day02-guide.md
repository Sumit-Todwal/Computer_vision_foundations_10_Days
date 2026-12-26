# Days 1 and 2 study guide

## Schedule for today

| Time | Activity |
| --- | --- |
| 30 min | Day 1 concepts and notes |
| 60 min | Run video experiments and inspect outputs |
| 30 min | Extend the script, answer questions and record findings |
| 45 min | Day 2 concepts and notes |
| 90 min | Train a small classifier and inspect validation results |
| 60 min | Test on new images and write the gap analysis |
| 30 min | Interview practice and journal |

This is about 5 hours 45 minutes of focused work, plus breaks and any installation or training delays. Use a notebook or Colab if training locally is slow.

## Day 1 — Images and video

### Understand

- An OpenCV colour image is usually a NumPy array with shape `(height, width, 3)`. Index as `image[y, x]`. OpenCV normally uses BGR channel order. Convert with `cv2.cvtColor(image, cv2.COLOR_BGR2RGB)` when RGB is expected.
- Video is a sequence of frames. FPS is frames per second. A 30 FPS clip has about 300 frames in 10 seconds. Codecs encode and decode video. Keyframes can be decoded independently of other frames in the usual interframe coding sense.
- Sampling reduces the frames you process. It also increases movement between observations and can miss short events. Resizing reduces spatial detail. A distant person may occupy very few pixels after resizing.
- Live streams can lag, drop frames or disconnect. A production reader needs timestamps and a reconnect strategy. The supplied exercise handles local files only.

### Practice

Run these in PowerShell from the workspace.

```powershell
python day01_video.py --demo --fps 30 --output outputs/day01_30
python day01_video.py --demo --fps 10 --output outputs/day01_10
python day01_video.py --demo --fps 5 --output outputs/day01_5
```

The synthetic source has 90 frames at 30 FPS. Expect 90, 30 and 15 saved crops respectively. Open `sampled.avi` and a few `crop_*.png` files in each folder. Compare movement between consecutive samples. Use `--video path\to\approved.mp4` in place of `--demo` for a local video.

Then edit `crop_frame` to return the left half of the image. Before running, predict its shape. Add `print(frame.shape, cropped.shape)` after the crop call and verify your prediction. Try resizing a frame with `cv2.resize(frame, (640, 360))` and compare detail.

If your supervisor provides an approved live stream, ask for the approved access method and use `cv2.VideoCapture` to inspect a few frames. Stream metadata can be missing or inaccurate. Avoid recording credentials in code or logs. This part is unverified on your machine.

### Notes to copy

**Pixel and image** — A pixel stores intensity or colour values. An image is a grid of pixels. Height and width describe its size. A colour image commonly has three channels.

**BGR and RGB** — OpenCV generally reads colour images in BGR order. Many other tools expect RGB. A channel-order mismatch can affect model predictions.

**FPS and sampling** — FPS describes frame rate. Sampling a 30 FPS video at 5 FPS keeps approximately one in six frames. Lower sampling rates save computation and may make motion tracking or brief events harder to capture.

**Resolution** — Higher resolution can preserve small details. Resizing reduces the number of pixels available for distant objects. Larger inputs usually require more computation.

### Interview questions

1. How many pixels are in a 1920 × 1080 image? Answer 2,073,600 pixels, or 6,220,800 channel values for a three-channel image.
2. What is the difference between FPS and resolution? FPS is temporal frequency. Resolution is spatial size.
3. Why can low FPS hurt tracking? Objects move farther between observations, making matches harder and short events easier to miss.
4. Why convert BGR to RGB? To match the channel order expected by the receiving model or library.

## Day 2 — Neural networks and transfer learning

### Understand

- A neural network transforms inputs through layers with learned weights. CNN filters can learn local patterns such as edges and more complex features in deeper layers.
- Training updates weights using a loss and an optimizer. Inference uses trained weights to make predictions.
- An epoch is one pass through the training data. A batch is a group of examples processed together.
- Train data updates weights. Validation data helps select settings. A held-out test set estimates performance after decisions are made.
- Overfitting means the model learns patterns specific to training data that generalize poorly. Domain shift means the deployment data differs from training data, such as in lighting or camera angle.
- Transfer learning starts with pretrained weights and adapts a model to a new task. Depending on the setup, some or all layers can be fine-tuned.

### Practice

Use a separate virtual environment or Colab for training. Installation and first model/dataset downloads require internet access. GPU is optional for this small exercise. In PowerShell, create and activate the environment using its interpreter directly.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install ultralytics matplotlib
```

In a Python script or notebook using that environment, train on the public MNIST160 digit dataset. This is a starter exercise that avoids collecting a full training dataset today. The first run downloads the model and dataset.

```python
from ultralytics import YOLO

model = YOLO("yolo26n-cls.pt")
model.train(data="mnist160", epochs=5, imgsz=64, batch=16, plots=True)
```

Use the output directory printed by training to find `results.csv`, plots and `weights/best.pt`. Plot the training and validation loss or accuracy columns available in that CSV. Record the actual run directory and scores. Five epochs is a quick experiment, so accuracy may be limited.

For a test on a different source, collect 20 clear photos of handwritten digits 0–9 with permission. Organize them into `external_digits/0/`, `external_digits/1/` and so on by true label. Load your best weights and predict on each folder. Check `model.names` to verify the class mapping before calculating accuracy.

```python
from pathlib import Path
from ultralytics import YOLO

model = YOLO("runs/classify/train/weights/best.pt")  # replace with printed run path
print(model.names)
correct = total = 0
for folder in sorted(Path("external_digits").iterdir()):
    if not folder.is_dir():
        continue
    for image in sorted(folder.iterdir()):
        if image.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        result = model.predict(str(image), verbose=False)[0]
        predicted = result.names[int(result.probs.top1)]
        correct += str(predicted) == folder.name
        total += 1
print(f"External accuracy: {correct}/{total}" if total else "No images found")
```

Compare external accuracy with validation accuracy. Save a few incorrect examples and describe likely causes. Twenty examples give a rough estimate only. If you cannot collect photos today, record that limitation and use a separate approved labeled source when available.

The internship plan also asks you to try a pretrained classifier on 20 personal photos and train a two-class model. The digit experiment is an accessible first pass. For the full deliverable, use a public two-class dataset with `train/class_name/` and `val/class_name/` folders, then evaluate on independent phone photos with the same classes. Use the same training API with `data` set to the dataset folder. For pretrained photo classification, use an ImageNet-trained classifier and inspect its `model.names` first. Some personal photos will have no matching class.

### Notes to copy

**CNN** — A convolutional neural network learns filters that respond to patterns in images. Deeper layers can combine features into more complex representations.

**Training and inference** — Training adjusts model parameters to reduce loss on training data. Inference uses learned parameters to predict outputs for new inputs.

**Data split** — Training learns parameters. Validation guides model selection. Testing measures performance on held-out examples.

**Overfitting** — Training performance improves while validation performance stalls or worsens. More representative data, regularization or early stopping may help.

**Transfer learning** — A pretrained model supplies useful learned features. Fine-tuning adapts some or all weights to a new task.

**Domain shift** — Differences in lighting, viewpoint or source can reduce performance on new data. Evaluate on representative samples and improve the training data.

### Interview questions

1. Why use a validation set? To choose settings and detect overfitting without using the final test set.
2. What does an epoch mean? One pass over the training dataset.
3. Why use transfer learning? Pretrained features can reduce data and training requirements.
4. Why might validation accuracy be 95% and real-world accuracy 70%? The validation data may be too similar to training data or unlike deployment footage. Check for leakage and test on representative footage.

## Evidence to record

In `learning-journal.md`, record the three sample counts, your crop shape, your classifier settings, validation and external accuracy, two mistakes and what you learned. Write a short paragraph explaining any accuracy gap and the next experiment you would run.

## Reading links

- [CS231n convolutional networks](https://cs231n.github.io/convolutional-networks/)
- [Ultralytics classification](https://docs.ultralytics.com/tasks/classify/)
- [Ultralytics classification dataset layout](https://docs.ultralytics.com/datasets/classify/)
