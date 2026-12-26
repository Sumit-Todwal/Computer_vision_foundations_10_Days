from ultralytics import YOLO

model = YOLO("yolo11n.pt")

for size in [640, 1280]:

    total_people = 0
    total_time = 0
    frames = 0

    results = model.predict(
        source="Sample_video.mp4",
        imgsz=size,
        conf=0.40,
        classes=[0],
        stream=True,
        save=True,
        project="outputs/day03",
        name=f"size_{size}",
        verbose=False
    )

    for result in results:
        total_people += len(result.boxes)
        total_time += result.speed["inference"]
        frames += 1

    print(f"\nImage size: {size}")
    print(f"Frames processed: {frames}")
    print(f"Average people per frame: {total_people / frames:.2f}")
    print(f"Average inference time: {total_time / frames:.2f} ms")