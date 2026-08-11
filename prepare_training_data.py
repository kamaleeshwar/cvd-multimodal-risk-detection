from pathlib import Path
import re
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import VotingClassifier, StackingClassifier

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier


DATA_PATH = Path("data/processed/lifestyle_cleaned_balanced.csv")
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


def prepare_data(df):
    y = df[TARGET_COLUMN].astype(str).str.strip().str.title().map({"No": 0, "Yes": 1})
    y = y.fillna(0).astype(int)

    X = df.drop(columns=[TARGET_COLUMN]).copy()
    X = pd.get_dummies(X, drop_first=False)

    cleaned_cols = [sanitize_feature_name(col) for col in X.columns]
    X.columns = make_unique_columns(cleaned_cols)

    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0)

    return X, y


def get_models(scale_pos_weight):
    lr = LogisticRegression(
        max_iter=3000,
        class_weight="balanced",
        random_state=42
    )

    xgb = XGBClassifier(
        n_estimators=250,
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
        n_estimators=250,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="binary",
        random_state=42,
        class_weight="balanced"
    )

    cat = CatBoostClassifier(
        iterations=250,
        depth=6,
        learning_rate=0.05,
        loss_function="Logloss",
        eval_metric="AUC",
        random_seed=42,
        verbose=0
    )

    voting = VotingClassifier(
        estimators=[
            ("xgb", xgb),
            ("lgbm", lgbm),
            ("cat", cat)
        ],
        voting="soft"
    )

    stacking = StackingClassifier(
        estimators=[
            ("xgb", xgb),
            ("lgbm", lgbm),
            ("cat", cat)
        ],
        final_estimator=LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42),
        stack_method="predict_proba",
        cv=5,
        n_jobs=-1
    )

    return {
        "LogisticRegression": lr,
        "XGBoost": xgb,
        "LightGBM": lgbm,
        "CatBoost": cat,
        "SoftVoting": voting,
        "Stacking": stacking
    }


def evaluate_model(name, model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        y_prob = y_pred.astype(float)

    return {
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "Recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "F1": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "ROC_AUC": round(roc_auc_score(y_test, y_prob), 4)
    }


def main():
    df = load_data()
    X, y = prepare_data(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    no_count = (y_train == 0).sum()
    yes_count = (y_train == 1).sum()
    scale_pos_weight = no_count / yes_count

    models = get_models(scale_pos_weight)

    results = []
    for name, model in models.items():
        print(f"Training: {name}")
        res = evaluate_model(name, model, X_train, X_test, y_train, y_test)
        results.append(res)

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(by=["ROC_AUC", "F1", "Recall"], ascending=False)

    print("\n=== LIFESTYLE MODEL COMPARISON ===")
    print(results_df.to_string(index=False))

    results_df.to_csv("results/lifestyle_model_comparison.csv", index=False)
    print("\nSaved to: results/lifestyle_model_comparison.csv")


if __name__ == "__main__":
    main()