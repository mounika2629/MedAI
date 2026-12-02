
from pathlib import Path

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


# 1. File paths
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "liver.csv"
MODEL_PATH = BASE_DIR / "liver_model.pkl"


# 2. Load dataset
if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

data = pd.read_csv(DATA_PATH)

# Clean column names
data.columns = data.columns.str.strip()

print("Liver dataset loaded successfully!")
print("Original dataset shape:", data.shape)


# 3. Identify target column
target_column = next(
    (col for col in data.columns if col.lower() == "dataset"),
    None
)

if target_column is None:
    raise ValueError(
        f"Target column 'Dataset' not found. Available columns: {list(data.columns)}"
    )


# 4. Clean column values
for column in data.columns:
    if data[column].dtype == "object":
        data[column] = data[column].apply(
            lambda value: value.strip() if isinstance(value, str) else value
        )
        data[column] = data[column].replace("", pd.NA)


# 5. Convert target labels
data[target_column] = pd.to_numeric(
    data[target_column], errors="coerce"
)

data = data.dropna(subset=[target_column])

# In this dataset:
# 1 = Liver disease
# 2 = No liver disease
data[target_column] = data[target_column].map({
    1: 1,
    2: 0
})

data = data.dropna(subset=[target_column])


# 6. Separate features and target
X = data.drop(columns=[target_column])
y = data[target_column].astype(int)

# Remove duplicate rows
combined = X.copy()
combined["_target_"] = y
combined = combined.drop_duplicates()

y = combined.pop("_target_")
X = combined


# 7. Identify numeric and categorical columns
categorical_columns = X.select_dtypes(
    include=["object"]
).columns.tolist()

numeric_columns = X.select_dtypes(
    exclude=["object"]
).columns.tolist()


# 8. Convert numeric columns safely
for column in numeric_columns:
    X[column] = pd.to_numeric(X[column], errors="coerce")


# 9. Check data
if X.empty or y.nunique() != 2:
    raise ValueError("Insufficient data for binary classification.")

print("Cleaned dataset shape:", X.shape)
print("\nClass distribution:")
print(y.value_counts())


# 10. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 11. Preprocessing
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


# 12. Create Random Forest model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    ))
])


# 13. Train model
model.fit(X_train, y_train)

print("\nLiver disease model training completed!")


# 14. Evaluate model
predictions = model.predict(X_test)

print(
    "\nModel Accuracy:",
    round(accuracy_score(y_test, predictions) * 100, 2),
    "%"
)

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))


# 15. Save model
joblib.dump(model, MODEL_PATH)

print("\nLiver model saved successfully!")
print("Saved location:", MODEL_PATH)
