
import cv2
import joblib
import pandas as pd
from pathlib import Path
from hand_detection import HandDetector

PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_FILE = PROJECT_DIR / "models" / "hand_sign_model.pkl"

model = joblib.load(MODEL_FILE)

cap = cv2.VideoCapture(0)
detector = HandDetector(max_hands=1)

if not cap.isOpened():
    print("ERROR: Webcam not found!")
    raise SystemExit

print("================================")
print("       ZORO PRO AI SYSTEM")
print("================================")
print("Hand Sign Recognition Active")
print("Press Q to quit.")

try:
    while True:
        success, frame = cap.read()

        if not success:
            break

        frame = cv2.flip(frame, 1)
        frame = detector.find_hands(frame)
        positions = detector.find_positions(frame)

        prediction = "Waiting..."

        if len(positions) == 21:
            xs = [p[1] for p in positions]
            ys = [p[2] for p in positions]

            wrist_x, wrist_y = xs[0], ys[0]
            scale = max(
                max(xs) - min(xs),
                max(ys) - min(ys),
                1
            )

            normalized_x = [
                (x - wrist_x) / scale for x in xs
            ]
            normalized_y = [
                (y - wrist_y) / scale for y in ys
            ]

            features = pd.DataFrame(
                [normalized_x + normalized_y],
                columns=model.feature_names_in_
            )

            prediction = model.predict(features)[0]

        # Application interface
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 110), (25, 15, 35), -1)

        cv2.putText(
            frame, "ZORO PRO",
            (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
            1, (255, 255, 255), 2
        )

        cv2.putText(
            frame, f"Recognized Sign: {prediction}",
            (20, 85), cv2.FONT_HERSHEY_SIMPLEX,
            0.9, (0, 255, 180), 2
        )

        cv2.imshow("ZORO PRO - AI Hand Sign Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    detector.close()
    cv2.destroyAllWindows()
