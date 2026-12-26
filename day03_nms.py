from ultralytics import YOLO

model = YOLO("yolo11n.pt")

for threshold in [0.45, 0.70]:

    total = 0
    frames = 0

    results = model.predict(
        source="Sample_video.mp4",
        conf=0.40,
        iou=threshold,
        imgsz=640,
        classes=[0],
        stream=True,
        save=True,
        project="outputs/day03",
        name=f"nms_{threshold}",
        verbose=False
    )

    for result in results:
        total += len(result.boxes)
        frames += 1

    print(f"\nNMS IoU: {threshold}")
    print("Frames:", frames)
    print("Total detections:", total)

print("Experiment completed")