import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.preprocessing import LabelEncoder

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

df = pd.read_csv("data/processed/lifestyle_cleaned.csv")
print("Dataset Shape:", df.shape)

df["HadHeartAttack"] = df["HadHeartAttack"].map({"Yes": 1, "No": 0})

X = df.drop(columns=["HadHeartAttack"])
y = df["HadHeartAttack"]

for col in X.select_dtypes(include="object").columns:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])


X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

class_0 = sum(y_train == 0)
class_1 = sum(y_train == 1)
scale_pos_weight = class_0 / class_1

print("Scale Pos Weight:", scale_pos_weight)

results = {}
xgb = XGBClassifier(
    n_estimators=400,
    max_depth=6,
    learning_rate=0.05,
    scale_pos_weight=scale_pos_weight,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)

xgb.fit(X_train, y_train)
xgb_proba = xgb.predict_proba(X_test)[:, 1]
xgb_roc = roc_auc_score(y_test, xgb_proba)

print("\n=== XGBoost ===")
print("ROC:", xgb_roc)
print(classification_report(y_test, (xgb_proba >= 0.4).astype(int)))

results["XGBoost"] = (xgb_roc, xgb)

lgbm = LGBMClassifier(
    n_estimators=400,
    max_depth=6,
    learning_rate=0.05,
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    n_jobs=-1
)

lgbm.fit(X_train, y_train)
lgbm_proba = lgbm.predict_proba(X_test)[:, 1]
lgbm_roc = roc_auc_score(y_test, lgbm_proba)

print("\n=== LightGBM ===")
print("ROC:", lgbm_roc)
print(classification_report(y_test, (lgbm_proba >= 0.4).astype(int)))

results["LightGBM"] = (lgbm_roc, lgbm)

cat = CatBoostClassifier(
    depth=6,
    iterations=400,
    learning_rate=0.05,
    verbose=0,
    class_weights=[1, scale_pos_weight],
    random_state=42
)

cat.fit(X_train, y_train)
cat_proba = cat.predict_proba(X_test)[:, 1]
cat_roc = roc_auc_score(y_test, cat_proba)

print("\n=== CatBoost ===")
print("ROC:", cat_roc)
print(classification_report(y_test, (cat_proba >= 0.4).astype(int)))

results["CatBoost"] = (cat_roc, cat)

best_model_name = max(results, key=lambda x: results[x][0])
best_roc, best_model = results[best_model_name]

print("\n=================================")
print("BEST MODEL:", best_model_name)
print("BEST ROC:", best_roc)
print("=================================")

joblib.dump(best_model, "models/lifestyle_best_model.pkl")
print("Best Lifestyle Model Saved.")