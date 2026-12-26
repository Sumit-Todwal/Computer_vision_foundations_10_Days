import cv2 as cv
from getpass import getpass
from pathlib import Path
from time import monotonic

url = input("Paste your provided RTSP URL: ").strip()
if not url:
    print("No URL was entered.")
    raise SystemExit

cap = cv.VideoCapture(url)

if not cap.isOpened():
    print("Cannot open stream")
    exit()

output = Path("outputs/rtsp")
output.mkdir(parents=True, exist_ok=True)

frame_count = 0
last_save = monotonic()

try:
    while True:
        ret, frame = cap.read()

        if not ret:
            print("Stream stopped or frame unavailable")
            break

        frame_count += 1
        height, width = frame.shape[:2]

        # Print dimensions once
        if frame_count == 1:
            print("Frame shape:", frame.shape)
            print("Width:", width, "Height:", height)
            print("Reported FPS:", cap.get(cv.CAP_PROP_FPS))

        # Draw on a copy of the original frame
        annotated = frame.copy()

        # Rectangle
        cv.rectangle(
            annotated,
            (100, 100), (350, 300),
            (0, 255, 0), 2
        )

        # Line
        cv.line(
            annotated,
            (0, height // 2), (width - 1, height // 2),
            (0, 0, 255), 2
        )

        # Text
        cv.putText(
            annotated,
            f"Frame: {frame_count}",
            (20, 40),
            cv.FONT_HERSHEY_SIMPLEX,
            1, (0, 255, 0), 2
        )

        # Crop the central region
        crop = frame[
            height // 4 : 3 * height // 4,
            width // 4 : 3 * width // 4
        ]

        # Resize and grayscale
        resized = cv.resize(frame, (640, 360))
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

        # Save a crop every five seconds
        if monotonic() - last_save >= 5:
            cv.imwrite(str(output / f"crop_{frame_count}.png"), crop)
            last_save = monotonic()

        cv.imshow("Annotated stream", annotated)
        cv.imshow("Crop", crop)
        cv.imshow("Resized", resized)
        cv.imshow("Grayscale", gray)

        if cv.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    cap.release()
    cv.destroyAllWindows()