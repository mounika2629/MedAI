
from pathlib import Path

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


# 1. Get the correct folder paths
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "heart.csv"
MODEL_PATH = BASE_DIR / "heart_model.pkl"


# 2. Define the dataset column names
columns = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "target"
]


# 3. Check whether the dataset exists
if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )


# 4. Load the dataset
data = pd.read_csv(
    DATA_PATH,
    header=None,
    names=columns,
    na_values="?",
    skipinitialspace=True
)

print("Heart disease dataset loaded successfully!")
print("Original dataset shape:", data.shape)


# 5. Convert all columns to numeric
data = data.apply(pd.to_numeric, errors="coerce")


# 6. Remove rows with missing target values
data = data.dropna(subset=["target"])


# 7. Convert target into binary classification
data["target"] = (data["target"] > 0).astype(int)


# 8. Separate input features and target
X = data.drop(columns=["target"])
y = data["target"]


# 9. Check dataset before training
if X.empty or y.nunique() < 2:
    raise ValueError(
        "Dataset does not contain enough valid data for training."
    )

print("Cleaned dataset shape:", data.shape)
print("Disease class distribution:")
print(y.value_counts())


# 10. Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 11. Create the Machine Learning pipeline
model = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),
    (
        "scaler",
        StandardScaler()
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        )
    )
])


# 12. Train the model
model.fit(X_train, y_train)

print("\nHeart disease model training completed!")


# 13. Evaluate the model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)


# 14. Save the trained model
joblib.dump(model, MODEL_PATH)

print("\nHeart disease model saved successfully!")
print("Saved location:", MODEL_PATH)
