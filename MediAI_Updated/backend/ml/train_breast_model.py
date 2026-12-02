
from pathlib import Path

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report


# 1. File paths
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "breast_cancer.csv"
MODEL_PATH = BASE_DIR / "breast_cancer_model.pkl"


# 2. Load dataset
data = pd.read_csv(DATA_PATH)

print("Breast cancer dataset loaded successfully!")
print("Dataset shape:", data.shape)


# 3. Separate features and target
X = data.drop("target", axis=1)
y = data["target"]

# Target: 0 = Malignant, 1 = Benign


# 4. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 5. Create SVM pipeline
model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        probability=True,
        class_weight="balanced",
        random_state=42
    ))
])


# 6. Train model
model.fit(X_train, y_train)

print("\nBreast cancer model training completed!")


# 7. Evaluate model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=["Malignant", "Benign"]
))


# 8. Save model
joblib.dump(model, MODEL_PATH)

print("\nBreast cancer model saved successfully!")
print("Saved location:", MODEL_PATH)
