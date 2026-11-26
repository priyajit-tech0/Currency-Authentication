import os
import numpy as np
import joblib

from feature_extraction import extract_features

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# --------------------------------
# 1. Dataset and model paths
# --------------------------------

DATASET_PATH = "dataset"

MODEL_PATH = "model/currency_model.pkl"


# --------------------------------
# 2. Load dataset
# --------------------------------

X = []
y = []

valid_extensions = (".jpg", ".jpeg", ".png", ".bmp")

print("Loading currency dataset...")


for class_name in os.listdir(DATASET_PATH):

    class_path = os.path.join(DATASET_PATH, class_name)

    if not os.path.isdir(class_path):
        continue

    image_count = 0

    for filename in os.listdir(class_path):

        if not filename.lower().endswith(valid_extensions):
            continue

        image_path = os.path.join(class_path, filename)

        try:

            features = extract_features(image_path)

            X.append(features)
            y.append(class_name)

            image_count += 1

        except Exception as e:

            print(f"Skipping {filename}: {e}")

    print(f"{class_name}: {image_count} images loaded")


# --------------------------------
# 3. Convert into NumPy arrays
# --------------------------------

X = np.array(X)
y = np.array(y)

if len(X) == 0:
    raise ValueError("No valid currency images found.")

if len(np.unique(y)) < 2:
    raise ValueError("At least two classes are required.")

class_counts = {name: np.sum(y == name) for name in np.unique(y)}

if min(class_counts.values()) < 2:
    raise ValueError("Each class needs at least two images.")


print("\nTotal images:", len(X))
print("Total categories:", len(np.unique(y)))


# --------------------------------
# 4. Split dataset
# --------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)


# --------------------------------
# 5. Train Random Forest
# --------------------------------

model = RandomForestClassifier(
    n_estimators=100, random_state=42, class_weight="balanced"
)

print("\nTraining currency classification model...")

model.fit(X_train, y_train)


# --------------------------------
# 6. Evaluate model
# --------------------------------

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nModel Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")

print(classification_report(y_test, predictions, zero_division=0))


# --------------------------------
# 7. Save trained model
# --------------------------------

os.makedirs("model", exist_ok=True)

joblib.dump(model, MODEL_PATH)

print("\nCurrency model saved successfully!")

print("Model location:", MODEL_PATH)
