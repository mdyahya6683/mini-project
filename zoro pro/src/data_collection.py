
import cv2
import csv
from pathlib import Path
from hand_detection import HandDetector

# Project paths
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_DIR / "dataset"
CSV_FILE = DATASET_DIR / "hand_signs.csv"

DATASET_DIR.mkdir(exist_ok=True)

HEADER = (
    ["label"]
    + [f"x{i}" for i in range(21)]
    + [f"y{i}" for i in range(21)]
)

# Load existing data, keeping only the latest sample per letter
samples = {}

if CSV_FILE.exists():
    with open(CSV_FILE, "r", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            label = row["label"]
            samples[label] = [
                row[column] for column in HEADER[1:]
            ]

def save_dataset():
    with open(CSV_FILE, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(HEADER)

        for label in sorted(samples):
            writer.writerow([label] + samples[label])

# Immediately remove old duplicate rows
save_dataset()

cap = cv2.VideoCapture(0)
detector = HandDetector(max_hands=1)

if not cap.isOpened():
    print("ERROR: Webcam not found!")
    raise SystemExit

print("\nZORO PRO - ONE SAMPLE PER LETTER")
print("--------------------------------")
print("Show a hand sign and press its letter.")
print("Pressing the same letter again replaces its sample.")
print("Press Q to quit.")

try:
    while True:
        success, frame = cap.read()

        if not success:
            print("Camera error!")
            break

        frame = cv2.flip(frame, 1)
        frame = detector.find_hands(frame)
        positions = detector.find_positions(frame)

        cv2.putText(
            frame,
            f"Saved letters: {len(samples)}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            "Press A-Z to save/replace | Q to quit",
            (10, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2
        )

        cv2.imshow("ZORO PRO - Dataset Collection", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if ord("a") <= key <= ord("z"):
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

                label = chr(key).upper()

                samples[label] = normalized_x + normalized_y
                save_dataset()

                print(
                    f"Saved {label} | "
                    f"Total unique letters: {len(samples)}"
                )
            else:
                print("No hand detected. Show your hand clearly.")

finally:
    cap.release()
    detector.close()
    cv2.destroyAllWindows()

print("Dataset collection finished.")
print("Unique letters saved:", len(samples))
