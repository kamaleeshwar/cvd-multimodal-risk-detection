import re
import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, auc, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# =========================
# PATHS
# =========================
models_dir = Path("ensemble_fusion")
results_dir = Path("results")

results_dir.mkdir(exist_ok=True)

clinical_data_path = "data/processed/clinical_clean.csv"
lifestyle_data_path = "data/processed/lifestyle_cleaned.csv"

# =========================
# CLEAN COLUMN FUNCTION
# =========================
def clean_column_name(name):
    name = str(name).strip()
    name = re.sub(r"[^A-Za-z0-9_]+", "_", name)
    name = re.sub(r"_+", "_", name)
    name = name.strip("_")
    return name

# =========================
# LOAD MODELS
# =========================
clinical_model = joblib.load(models_dir / "clinical_ensemble_model.pkl")
lifestyle_model = joblib.load(models_dir / "lifestyle_ensemble_model.pkl")
fusion_model = joblib.load(models_dir / "fusion_model.pkl")

clinical_features = joblib.load(models_dir / "clinical_ensemble_model_features.pkl")
lifestyle_features = joblib.load(models_dir / "lifestyle_ensemble_model_features.pkl")

# =========================
# LOAD DATA
# =========================
clinical_df = pd.read_csv(clinical_data_path)
lifestyle_df = pd.read_csv(lifestyle_data_path)

y_true = lifestyle_df["HadHeartAttack"].map({
    "No":0,"Yes":1,"NO":0,"YES":1,"no":0,"yes":1
})

# =========================
# CLINICAL INPUT
# =========================
X_clin = clinical_df[clinical_features]

# =========================
# LIFESTYLE INPUT
# =========================
X_life_raw = lifestyle_df.drop(columns=["HadHeartAttack"])
X_life_encoded = pd.get_dummies(X_life_raw)

X_life_encoded.columns = [clean_column_name(col) for col in X_life_encoded.columns]
X_life_encoded = X_life_encoded.loc[:, ~X_life_encoded.columns.duplicated()]

X_life = X_life_encoded.reindex(columns=lifestyle_features, fill_value=0)

# =========================
# ALIGN LENGTH
# =========================
min_len = min(len(X_clin), len(X_life), len(y_true))

X_clin = X_clin.iloc[:min_len]
X_life = X_life.iloc[:min_len]
y_true = y_true.iloc[:min_len]

# =========================
# MODEL PROBABILITIES
# =========================
clinical_prob = clinical_model.predict_proba(X_clin)[:,1]
lifestyle_prob = lifestyle_model.predict_proba(X_life)[:,1]

fusion_input = pd.DataFrame({
    "clinical_prob": clinical_prob,
    "lifestyle_prob": lifestyle_prob
})

# =========================
# TRAIN TEST SPLIT (same as training)
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    fusion_input,
    y_true,
    test_size=0.2,
    random_state=42,
    stratify=y_true
)

# =========================
# FUSION PREDICTION
# =========================
y_prob = fusion_model.predict_proba(X_test)[:,1]

threshold = 0.75
y_pred = (y_prob >= threshold).astype(int)

# =========================
# ROC CURVE
# =========================
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6,5))

plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {roc_auc:.2f})", linewidth=2)

plt.plot([0,1],[0,1],'--', linewidth=1)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.title("ROC Curve - Multimodal Fusion Model")

plt.legend(loc="lower right")

roc_path = results_dir / "roc_curve.png"

plt.savefig(roc_path, dpi=300, bbox_inches="tight")

plt.close()

print("ROC Curve saved →", roc_path)

# =========================
# CONFUSION MATRIX
# =========================
cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(cm)

fig, ax = plt.subplots(figsize=(5,5))

disp.plot(cmap="Blues", ax=ax)

plt.title("Confusion Matrix - Multimodal Fusion Model")

cm_path = results_dir / "confusion_matrix.png"

plt.savefig(cm_path, dpi=300, bbox_inches="tight")

plt.close()

print("Confusion Matrix saved →", cm_path)

print("\nROC-AUC:", roc_auc)