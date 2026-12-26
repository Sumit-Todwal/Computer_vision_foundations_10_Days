from ultralytics import YOLO

# Load a pretrained object detection model
model = YOLO("yolo11n.pt")

# Run detection on your sample video
results = model.predict(
    source="classroom.mp4",
    conf=0.40,
    classes=[0],
    stream=True,
    save=True,
    project="outputs/day03",
    name="people"
)
people = 0
for result in results:
    people += len(result.boxes)
    print("People detected:", len(result.boxes))

print("Total people detected:", people)
print("Detection completed")