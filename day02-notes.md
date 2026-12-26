# Day 2 — Neural networks and transfer learning

## Short notes for interviews

- **CNN** — A convolutional neural network learns filters that respond to local image patterns. Deeper layers can combine features into more complex representations.
- **Training** — The model updates its weights to reduce a loss on training examples.
- **Inference** — The trained model predicts outputs using its learned weights.
- **Epoch** — One pass through the training dataset. A batch is a group of examples processed together.
- **Train, validation and test** — Training updates weights, validation guides model selection, and the held-out test set measures final performance.
- **Overfitting** — A model learns training-specific patterns that generalize poorly. Watch for training performance improving while validation performance stalls or worsens.
- **Transfer learning** — Start with pretrained weights and adapt some or all layers to a new task.
- **Domain shift** — The distribution of new images differs from training data, for example through lighting, viewpoint or camera height.
- **Accuracy** — Correct predictions divided by total predictions. Confidence is a model score and can be high for incorrect predictions.

## Experiment results

The exercise fine-tuned YOLO11n-cls on scikit-learn's bundled 0/1 handwritten digits. Images are originally 8 × 8 and were resized to 64 × 64. The fixed, stratified split contains 230 training, 58 validation and 72 test images. Training used three epochs on CPU, batch size 16, seed 42.

Best checkpoint accuracy on the original dataset splits was 99.6% training, 98.3% validation and 100.0% on the held-out test set (72/72). This small test set does not establish performance on phone images.

Plot: `outputs/day02/train_val_accuracy.png`. Epoch loss and validation accuracy are in `outputs/day02/run/results.csv`. Trained weights are in `outputs/day02/run/weights/best.pt`.

## External test reflection

The original validation images came from the same digit dataset as training. Phone photos may differ in background, lighting, scale and handwriting. Measure accuracy on 20 independently collected photos before estimating the gap. Inspect mistakes and consider collecting representative training data, applying consistent preprocessing and evaluating again on a separate held-out set.

The external folder evaluation returned 19/20 = 95.0%. Validation accuracy was 98.3%, a difference of 3.3 percentage points. One image labeled 0 was predicted as 1 with approximately 87.2% confidence. The folder labels were used as ground truth. Confirm the image and label before attributing the error to a particular cause.

## Reproduce

From PowerShell in the workspace:

```powershell
python day02_classifier.py prepare
python day02_classifier.py train
python day02_classifier.py test
python day02_classifier.py report
```

Training downloads pretrained weights on the first run. The current system Python has the required training packages installed. For independent phone photos, put ten images of handwritten 0 in `outputs/day02/external/0/` and ten of handwritten 1 in `outputs/day02/external/1/`. Run `python day02_classifier.py external`. Predictions and confidence scores are saved in `outputs/day02/external_predictions.csv`.

The model expects a single digit per image. Crop around the digit consistently. The training images have bright digits on dark backgrounds, so record whether you invert phone images before testing. Keep an untouched set for final evaluation.

For the separate pretrained photo exercise, place up to 20 ordinary photos in `outputs/day02/photos/` and run `python day02_classifier.py photos`. Compare predicted labels and confidence with what you see. The pretrained model uses ImageNet classes, which may not cover every photo.
