from pathlib import Path
import re
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier


DATA_PATH = Path("data/processed/lifestyle_cleaned.csv")
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODELS_DIR / "lifestyle_ensemble_model.pkl"
FEATURES_PATH = MODELS_DIR / "lifestyle_ensemble_model_features.pkl"
TESTSET_PATH = MODELS_DIR / "lifestyle_test_data.pkl"

TARGET_COLUMN = "HadHeartAttack"


def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Lifestyle dataset not found: {DATA_PATH}")
    return pd.read_csv(DATA_PATH)


def sanitize_feature_name(name: str) -> str:
    name = str(name).strip()
    name = re.sub(r"[^A-Za-z0-9_]+", "_", name)
    name = re.sub(r"_+", "_", name)
    name = name.strip("_")
    return name if name else "feature"


def make_unique_columns(columns):
    seen = {}
    unique_cols = []

    for col in columns:
        if col not in seen:
            seen[col] = 0
            unique_cols.append(col)
        else:
            seen[col] += 1
            unique_cols.append(f"{col}_{seen[col]}")
    return unique_cols


def prepare_data(df: pd.DataFrame):
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found")

    y = df[TARGET_COLUMN].astype(str).str.strip().str.title().map({"No": 0, "Yes": 1})
    y = y.fillna(0).astype(int)

    X = df.drop(columns=[TARGET_COLUMN]).copy()
    X = pd.get_dummies(X, drop_first=False)

    cleaned_cols = [sanitize_feature_name(col) for col in X.columns]
    cleaned_cols = make_unique_columns(cleaned_cols)
    X.columns = cleaned_cols

    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0)

    return X, y


def build_model(scale_pos_weight: float):
    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        scale_pos_weight=scale_pos_weight
    )

    lgbm = LGBMClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="binary",
        random_state=42,
        class_weight="balanced"
    )

    cat = CatBoostClassifier(
        iterations=300,
        depth=6,
        learning_rate=0.05,
        loss_function="Logloss",
        eval_metric="AUC",
        random_seed=42,
        verbose=0
    )

    meta = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    )

    model = StackingClassifier(
        estimators=[
            ("xgb", xgb),
            ("lgbm", lgbm),
            ("cat", cat)
        ],
        final_estimator=meta,
        stack_method="predict_proba",
        passthrough=False,
        cv=5,
        n_jobs=-1
    )

    return model


def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print("\n=== LIFESTYLE ENSEMBLE METRICS ===")
    print("Accuracy :", round(accuracy_score(y_test, y_pred), 4))
    print("Precision:", round(precision_score(y_test, y_pred, zero_division=0), 4))
    print("Recall   :", round(recall_score(y_test, y_pred, zero_division=0), 4))
    print("F1 Score :", round(f1_score(y_test, y_pred, zero_division=0), 4))
    print("ROC-AUC  :", round(roc_auc_score(y_test, y_prob), 4))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))


def main():
    df = load_data()
    print("Loaded shape:", df.shape)

    X, y = prepare_data(df)

    print("\nFeature matrix shape:", X.shape)
    print("Target distribution:")
    print(y.value_counts())

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    no_count = (y_train == 0).sum()
    yes_count = (y_train == 1).sum()
    scale_pos_weight = no_count / yes_count

    print("\nTrain shape:", X_train.shape)
    print("Test shape :", X_test.shape)
    print("scale_pos_weight:", round(scale_pos_weight, 4))

    model = build_model(scale_pos_weight)
    model.fit(X_train, y_train)

    evaluate(model, X_test, y_test)

    joblib.dump(model, MODEL_PATH)
    joblib.dump(X.columns.tolist(), FEATURES_PATH)
    joblib.dump(
        {
            "X_test": X_test,
            "y_test": y_test
        },
        TESTSET_PATH
    )

    print(f"\nSaved model to: {MODEL_PATH}")
    print(f"Saved features to: {FEATURES_PATH}")
    print(f"Saved test bundle to: {TESTSET_PATH}")


if __name__ == "__main__":
    main()