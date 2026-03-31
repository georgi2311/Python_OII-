import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

CSV_PATH = "data/features/sit_to_stand_features.csv"

def main():
    df = pd.read_csv(CSV_PATH)

    # drop rows with missing values just in case
    df = df.dropna().copy()

    y = df["label"].astype(int)

    # features to use (exclude label + path)
    drop_cols = {"label", "video_path"}
    X = df[[c for c in df.columns if c not in drop_cols]]

    # split (stratified because classes are imbalanced: 79 vs 48)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # --- Model 1: Logistic Regression (scaled) ---
    logreg = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ))
    ])

    logreg.fit(X_train, y_train)
    pred_lr = logreg.predict(X_test)

    # --- Model 2: Random Forest (no scaling needed) ---
    rf = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced_subsample"
    )
    rf.fit(X_train, y_train)
    pred_rf = rf.predict(X_test)

    def print_metrics(name, y_true, y_pred):
        print("\n" + "="*60)
        print(name)
        print("="*60)
        print("Accuracy :", accuracy_score(y_true, y_pred))
        print("Precision:", precision_score(y_true, y_pred, zero_division=0))
        print("Recall   :", recall_score(y_true, y_pred, zero_division=0))
        print("F1       :", f1_score(y_true, y_pred, zero_division=0))
        print("Confusion matrix:\n", confusion_matrix(y_true, y_pred))
        print("\nReport:\n", classification_report(y_true, y_pred, zero_division=0))

    print("Train size:", len(X_train), "| Test size:", len(X_test))
    print("Train label counts:\n", y_train.value_counts())
    print("Test label counts:\n", y_test.value_counts())

    print_metrics("Logistic Regression", y_test, pred_lr)
    print_metrics("Random Forest", y_test, pred_rf)

if __name__ == "__main__":
    main()
