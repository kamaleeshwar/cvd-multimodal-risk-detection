import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from multimodal_fusion import MultimodalFusionModel


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"

clinical_path = DATA_DIR / "clinical_clean.csv"
lifestyle_path = DATA_DIR / "lifestyle_cleaned.csv"


# Load model
fusion_model = MultimodalFusionModel()

# Load data
clinical_df = pd.read_csv(clinical_path)
lifestyle_df = pd.read_csv(lifestyle_path)

# Targets
yc = pd.to_numeric(clinical_df["target"], errors="coerce").fillna(0).astype(int)

yl = (
    lifestyle_df["HadHeartAttack"]
    .astype(str)
    .str.lower()
    .map({"yes": 1, "no": 0})
    .fillna(0)
    .astype(int)
)

# Features
Xc = clinical_df.drop(columns=["target"])
Xl = lifestyle_df.drop(columns=["HadHeartAttack"])

# Split
Xc_train, Xc_test, yc_train, yc_test = train_test_split(Xc, yc, test_size=0.2, random_state=42)
Xl_train, Xl_test, yl_train, yl_test = train_test_split(Xl, yl, test_size=0.2, random_state=42)

# Align
n = min(len(Xc_test), len(Xl_test))
Xc_test = Xc_test.sample(n=n, random_state=42).reset_index(drop=True)
yc_test = yc_test.sample(n=n, random_state=42).reset_index(drop=True)
Xl_test = Xl_test.sample(n=n, random_state=42).reset_index(drop=True)
yl_test = yl_test.sample(n=n, random_state=42).reset_index(drop=True)

# Fusion ground truth
y_true = np.maximum(yc_test.values, yl_test.values)

# Predictions
preds = []
probs = []

for i in range(n):
    clinical_sample = Xc_test.iloc[i].to_dict()
    lifestyle_sample = Xl_test.iloc[i].to_dict()

    result = fusion_model.predict(clinical_sample, lifestyle_sample)

    preds.append(result["final_prediction"])
    probs.append(result["final_multimodal_risk"])

preds = np.array(preds)
probs = np.array(probs)

# Metrics
print("\n=== MULTIMODAL METRICS ===")
print("Accuracy :", accuracy_score(y_true, preds))
print("Precision:", precision_score(y_true, preds))
print("Recall   :", recall_score(y_true, preds))
print("F1 Score :", f1_score(y_true, preds))
print("ROC-AUC  :", roc_auc_score(y_true, probs))