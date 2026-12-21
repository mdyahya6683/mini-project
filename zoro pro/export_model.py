import json
import joblib
from pathlib import Path

model = joblib.load("models/hand_sign_model.pkl")

trees = []

for estimator in model.estimators_:
    tree = estimator.tree_

    trees.append({
        "left": tree.children_left.tolist(),
        "right": tree.children_right.tolist(),
        "feature": tree.feature.tolist(),
        "threshold": tree.threshold.tolist(),
        "values": tree.value[:, 0, :].tolist()
    })

data = {
    "classes": [str(c) for c in model.classes_],
    "features": list(model.feature_names_in_),
    "trees": trees
}

with open("model.json", "w") as file:
    json.dump(data, file)

print("SUCCESS! AI MODEL EXPORTED.")
print("Classes:", data["classes"])
print("Total trees:", len(trees))
print("Saved as: model.json")