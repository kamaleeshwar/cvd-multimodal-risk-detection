from pathlib import Path
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import VotingClassifier, StackingClassifier

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier


DATA_PATH = Path("data/processed/clinical_clean.csv")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = RESULTS_DIR / "clinical_model_comparison.csv"

TARGET_COLUMN = "target"


def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Clinical dataset not found: {DATA_PATH}")
    return pd.read_csv(DATA_PATH)


def prepare_data(df):
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found")

    X = df.drop(columns=[TARGET_COLUMN]).copy()
    y = pd.to_numeric(df[TARGET_COLUMN], errors="coerce").fillna(0).astype(int)

    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0)

    return X, y


def get_models(scale_pos_weight):
    lr = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    )

    xgb = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        scale_pos_weight=scale_pos_weight
    )

    lgbm = LGBMClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="binary",
        random_state=42,
        class_weight="balanced"
    )

    cat = CatBoostClassifier(
        iterations=200,
        depth=4,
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
        final_estimator=LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ),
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
        X,
        y,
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

    print("\n=== CLINICAL MODEL COMPARISON ===")
    print(results_df.to_string(index=False))

    results_df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()