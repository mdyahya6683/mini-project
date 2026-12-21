
import pandas as pd
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier

# Project paths
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATASET_FILE = PROJECT_DIR / "dataset" / "hand_signs.csv"
MODEL_DIR = PROJECT_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

MODEL_FILE = MODEL_DIR / "hand_sign_model.pkl"

print("ZORO PRO - AI MODEL TRAINING")
print("----------------------------")

# Load dataset
data = pd.read_csv(DATASET_FILE)

if data.empty:
    raise ValueError("Dataset is empty! Collect hand signs first.")

# Separate input features and labels
X = data.drop(columns=["label"])
y = data["label"]

# Train Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X, y)

# Save trained model
joblib.dump(model, MODEL_FILE)

print("\nTraining completed successfully!")
print("Total samples:", len(data))
print("Recognized letters:", sorted(y.unique()))
print("Model saved at:", MODEL_FILE)
