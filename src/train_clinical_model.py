from pathlib import Path
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


DATA_PATH = Path("data/processed/clinical_clean.csv")
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODELS_DIR / "clinical_model.pkl"
FEATURES_PATH = MODELS_DIR / "clinical_model_features.pkl"
TESTSET_PATH = MODELS_DIR / "clinical_test_data.pkl"

TARGET_COLUMN = "target"

FINAL_CLINICAL_FEATURES = [
    "sex",
    "age",
    "Smkr",
    "oldpeak",
    "fbs",
    "cp",
    "restecg",
    "exang",
    "chol",
    "trestbps",
    "diaBP",
    "BMI",
    "heartRate",
    "glucose",
]


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Clinical dataset not found: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    if df.empty:
        raise ValueError("Clinical dataset is empty")
    return df


def validate_columns(df: pd.DataFrame):
    missing = [col for col in FINAL_CLINICAL_FEATURES + [TARGET_COLUMN] if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in clinical dataset: {missing}")


def prepare_data(df: pd.DataFrame):
    validate_columns(df)

    X = df[FINAL_CLINICAL_FEATURES].copy()
    y = pd.to_numeric(df[TARGET_COLUMN], errors="coerce").fillna(0).astype(int)

    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    return X, y


def build_model() -> Pipeline:
    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=3000,
                    class_weight="balanced",
                    random_state=42,
                    solver="liblinear",
                ),
            ),
        ]
    )
    return model


def evaluate(model, X_test: pd.DataFrame, y_test: pd.Series):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print("\n=== FINAL CLINICAL MODEL METRICS ===")
    print("Accuracy :", round(accuracy_score(y_test, y_pred), 4))
    print("Precision:", round(precision_score(y_test, y_pred, zero_division=0), 4))
    print("Recall   :", round(recall_score(y_test, y_pred, zero_division=0), 4))
    print("F1 Score :", round(f1_score(y_test, y_pred, zero_division=0), 4))
    print("ROC-AUC  :", round(roc_auc_score(y_test, y_prob), 4))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, digits=4, zero_division=0))

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_prob),
    }


def main():
    print("Loading clinical dataset...")
    df = load_data()
    print("Loaded shape:", df.shape)

    X, y = prepare_data(df)

    print("\nUsing final clinical features:")
    print(FINAL_CLINICAL_FEATURES)

    print("\nTarget distribution:")
    print(y.value_counts(dropna=False))
    print("\nTarget proportion:")
    print(y.value_counts(normalize=True).round(4))

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    print("\nTrain shape:", X_train.shape)
    print("Test shape :", X_test.shape)

    model = build_model()
    print("\nTraining final clinical Logistic Regression model...")
    model.fit(X_train, y_train)

    metrics = evaluate(model, X_test, y_test)

    joblib.dump(model, MODEL_PATH)
    joblib.dump(FINAL_CLINICAL_FEATURES, FEATURES_PATH)
    joblib.dump(
        {
            "X_test": X_test,
            "y_test": y_test,
            "metrics": metrics,
            "feature_names": FINAL_CLINICAL_FEATURES,
        },
        TESTSET_PATH,
    )

    print(f"\nSaved model to: {MODEL_PATH}")
    print(f"Saved features to: {FEATURES_PATH}")
    print(f"Saved test bundle to: {TESTSET_PATH}")


if __name__ == "__main__":
    main()