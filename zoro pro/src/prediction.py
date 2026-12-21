
import cv2
import joblib
import pandas as pd
from pathlib import Path
from hand_detection import HandDetector

# Project paths
PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_FILE = PROJECT_DIR / "models" / "hand_sign_model.pkl"

# Load trained AI model
model = joblib.load(MODEL_FILE)

# Start webcam
cap = cv2.VideoCapture(0)
detector = HandDetector(max_hands=1)

if not cap.isOpened():
    print("ERROR: Webcam not found!")
    raise SystemExit

print("ZORO PRO - LIVE HAND SIGN RECOGNITION")
print("Press Q to exit.")

try:
    while True:
        success, frame = cap.read()

        if not success:
            break

        frame = cv2.flip(frame, 1)
        frame = detector.find_hands(frame)
        positions = detector.find_positions(frame)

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

            cv2.putText(
                frame,
                f"Prediction: {prediction}",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.5,
                (0, 255, 0),
                3
            )

        else:
            cv2.putText(
                frame,
                "Show one hand",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )

        cv2.imshow("ZORO PRO - Live Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    detector.close()
    cv2.destroyAllWindows()
