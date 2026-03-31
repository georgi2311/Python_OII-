import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
import joblib
import os

CSV_PATH = "data/features/knee_extension_features.csv"
MODEL_OUT = "models/knee_extension_rf_video.joblib"

def main():
    df = pd.read_csv(CSV_PATH).dropna().copy()
    y = df["label"].astype(int)
    X = df.drop(columns=["label", "video_path"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    rf = RandomForestClassifier(
        n_estimators=400,
        random_state=42,
        class_weight="balanced_subsample"
    )
    rf.fit(X_train, y_train)
    pred = rf.predict(X_test)

    print("Accuracy:", accuracy_score(y_test, pred))
    print("F1:", f1_score(y_test, pred, zero_division=0))
    print("Confusion matrix:\n", confusion_matrix(y_test, pred))
    print("\nReport:\n", classification_report(y_test, pred, zero_division=0))

    os.makedirs("models", exist_ok=True)
    joblib.dump({"model": rf, "feature_cols": list(X.columns)}, MODEL_OUT)
    print("Saved model:", MODEL_OUT)

if __name__ == "__main__":
    main()
