
from pathlib import Path

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


# 1. File paths
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "kidney.csv"
MODEL_PATH = BASE_DIR / "kidney_model.pkl"


# 2. Check dataset
if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")


# 3. Load dataset
data = pd.read_csv(DATA_PATH, na_values=["?", "\t?", ""])

data.columns = data.columns.str.strip().str.lower()

print("Kidney dataset loaded successfully!")
print("Original shape:", data.shape)


# 4. Identify target column
if "classification" in data.columns:
    target_column = "classification"
elif "class" in data.columns:
    target_column = "class"
else:
    raise ValueError("Target column 'classification' or 'class' not found.")


# 5. Remove unnecessary ID column
if "id" in data.columns:
    data = data.drop(columns=["id"])


# 6. Clean text values
for column in data.columns:
    if data[column].dtype == "object":
        data[column] = data[column].apply(
            lambda value: value.strip().lower()
            if isinstance(value, str)
            else value
        )

        data[column] = data[column].replace(
            ["?", "", "\t?", "nan", "none"],
            pd.NA
        )


# 7. Clean target values
data[target_column] = data[target_column].replace({
    "ckd\t": "ckd",
    "notckd\t": "notckd"
})

data = data.dropna(subset=[target_column])

data[target_column] = data[target_column].map({
    "ckd": 1,
    "notckd": 0
})

data = data.dropna(subset=[target_column])


# 8. Separate features and target
X = data.drop(columns=[target_column])
y = data[target_column].astype(int)


# 9. Define numeric and categorical columns
numeric_columns = [
    column for column in X.columns
    if column in [
        "age", "bp", "sg", "al", "su",
        "bgr", "bu", "sc", "sod", "pot",
        "hemo", "pcv", "wc", "rc"
    ]
]

categorical_columns = [
    column for column in X.columns
    if column not in numeric_columns
]


# 10. Convert numeric columns into numbers
for column in numeric_columns:
    X[column] = pd.to_numeric(X[column], errors="coerce")

# Keep categorical columns as text
for column in categorical_columns:
    X[column] = X[column].astype("object")


# 11. Check dataset
if X.empty or y.nunique() != 2:
    raise ValueError("Insufficient data or target classes for training.")

print("Cleaned dataset shape:", X.shape)
print("\nClass distribution:")
print(y.value_counts())


# 12. Split training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 13. Preprocess numeric and categorical data
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_columns),
    ("categorical", categorical_pipeline, categorical_columns)
])


# 14. Create Random Forest model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    ))
])


# 15. Train model
model.fit(X_train, y_train)

print("\nKidney disease model training completed!")


# 16. Evaluate model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))


# 17. Save model
joblib.dump(model, MODEL_PATH)

print("\nKidney model saved successfully!")
print("Saved location:", MODEL_PATH)
