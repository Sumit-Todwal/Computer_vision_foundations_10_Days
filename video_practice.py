import cv2 as cv

cap = cv.VideoCapture("sample_video.mp4")

if not cap.isOpened():
    print("Cannot open video")
    exit()

frame_count = 0

try:
    while True:
        ret, frame = cap.read()

        if not ret:
            print("Video finished")
            break

        frame_count += 1
        height, width = frame.shape[:2]

        # 1. Convert to grayscale
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

        # 2. Resize
        resized = cv.resize(frame, (640, 360))

        # 3. Crop centre region
        crop = frame[
            height // 4 : 3 * height // 4,
            width // 4 : 3 * width // 4
        ]

        # 4. Draw rectangle
        marked = frame.copy()
        cv.rectangle(
            marked,
            (width // 4, height // 4),
            (3 * width // 4, 3 * height // 4),
            (0, 255, 0),
            2
        )

        # 5. Add text
        cv.putText(
            marked,
            f"Frame: {frame_count}",
            (20, 40),
            cv.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv.imshow("Original with rectangle", marked)
        cv.imshow("Grayscale", gray)
        cv.imshow("Resized", resized)
        cv.imshow("Crop", crop)

        if cv.waitKey(30) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    cv.destroyAllWindows()