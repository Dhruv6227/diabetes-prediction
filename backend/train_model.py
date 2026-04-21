"""
=============================================================================
  Diabetes Prediction Model — Training Pipeline
  Dataset: PIMA Indians Diabetes Dataset
  Model: RandomForestClassifier wrapped in an sklearn Pipeline with
         StandardScaler to prevent data-leakage at inference time.
=============================================================================
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

# ── Configuration ────────────────────────────────────────────────────────────
DATASET_URL = (
    "https://raw.githubusercontent.com/jbrownlee/Datasets/master/"
    "pima-indians-diabetes.data.csv"
)

FEATURE_NAMES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]

TARGET_NAME = "Outcome"
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")
RANDOM_STATE = 42
TEST_SIZE = 0.2


def load_dataset() -> pd.DataFrame:
    """
    Load the PIMA Indians Diabetes dataset from a public URL.
    The dataset has no header row, so we assign column names manually.
    """
    columns = FEATURE_NAMES + [TARGET_NAME]
    print("📥  Downloading PIMA Indians Diabetes dataset ...")
    df = pd.read_csv(DATASET_URL, header=None, names=columns)
    print(f"✅  Dataset loaded — {df.shape[0]} samples, {df.shape[1]} columns\n")
    return df


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    Replace biologically impossible zero-values with NaN and
    impute them with the column median (robust to outliers).
    Columns that legitimately can be 0 (e.g. Pregnancies) are skipped.
    """
    zero_invalid_cols = [
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
    ]
    df[zero_invalid_cols] = df[zero_invalid_cols].replace(0, np.nan)

    for col in zero_invalid_cols:
        median_val = df[col].median()
        df[col].fillna(median_val, inplace=True)
        print(f"   • {col}: replaced 0s with median = {median_val:.1f}")

    print()
    return df


def build_pipeline() -> Pipeline:
    """
    Construct an sklearn Pipeline that bundles StandardScaler with a
    RandomForestClassifier.  This ensures the scaler is saved alongside
    the model so that inference uses identical preprocessing.
    """
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=12,
                    min_samples_split=5,
                    min_samples_leaf=2,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    return pipeline


def evaluate(pipeline: Pipeline, X_test, y_test) -> None:
    """Print a comprehensive evaluation report on the held-out test set."""
    y_pred = pipeline.predict(X_test)

    print("━" * 50)
    print("  MODEL EVALUATION REPORT")
    print("━" * 50)
    print(f"  Accuracy  : {accuracy_score(y_test, y_pred):.4f}")
    print(f"  Precision : {precision_score(y_test, y_pred):.4f}")
    print(f"  Recall    : {recall_score(y_test, y_pred):.4f}")
    print(f"  F1 Score  : {f1_score(y_test, y_pred):.4f}")
    print("━" * 50)
    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred, target_names=["Healthy", "At Risk"]))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print()


def main():
    # 1. Load & preprocess
    df = load_dataset()
    df = preprocess(df)

    # 2. Split features / target
    X = df[FEATURE_NAMES]
    y = df[TARGET_NAME]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"🔀  Train/Test split — Train: {len(X_train)}, Test: {len(X_test)}\n")

    # 3. Build & train pipeline
    pipeline = build_pipeline()
    print("🏋️  Training RandomForest pipeline ...")
    pipeline.fit(X_train, y_train)
    print("✅  Training complete!\n")

    # 4. Cross-validation
    cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring="accuracy")
    print(f"📊  5-Fold CV Accuracy: {cv_scores.mean():.4f} (± {cv_scores.std():.4f})\n")

    # 5. Evaluation
    evaluate(pipeline, X_test, y_test)

    # 6. Save pipeline
    joblib.dump(pipeline, MODEL_PATH)
    print(f"💾  Pipeline saved → {MODEL_PATH}")
    print("    (includes StandardScaler + RandomForestClassifier)\n")


if __name__ == "__main__":
    main()
