import pandas as pd
import joblib
from pathlib import Path

print("Starting multimodal debug pipeline...")

# =========================================================
# BASE PATHS
# =========================================================
BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# =========================================================
# HELPER
# =========================================================
def find_file(base_dir, possible_names):
    for name in possible_names:
        matches = list(base_dir.rglob(name))
        if matches:
            return matches[0]
    return None

# =========================================================
# LOAD MODELS
# =========================================================
print("\nLoading models...")
clinical_model = joblib.load(MODELS_DIR / "clinical_best_model.pkl")
lifestyle_model = joblib.load(MODELS_DIR / "lifestyle_best_model.pkl")

print("[OK] Clinical model loaded:", type(clinical_model))
print("[OK] Lifestyle model loaded:", type(lifestyle_model))

# =========================================================
# LOAD CLINICAL TEST DATA
# =========================================================
print("\nSearching clinical encoded test file...")
clinical_test_path = find_file(BASE_DIR, [
    "X_test_clinical.csv",
    "clinical_test.csv"
])

if clinical_test_path is None:
    raise FileNotFoundError("Clinical encoded test CSV not found.")

print("Clinical test file found:", clinical_test_path)

clinical_test = pd.read_csv(clinical_test_path)
print("[OK] Clinical test shape before align:", clinical_test.shape)

clinical_feature_file = MODELS_DIR / "clinical_ensemble_model_features.pkl"
if not clinical_feature_file.exists():
    raise FileNotFoundError(f"Missing file: {clinical_feature_file}")

clinical_features = joblib.load(clinical_feature_file)
print("[OK] Clinical feature count:", len(clinical_features))

clinical_test = clinical_test.reindex(columns=clinical_features, fill_value=0)
print("[OK] Clinical test shape after align:", clinical_test.shape)

# =========================================================
# LOAD RAW/CLEANED LIFESTYLE DATA
# =========================================================
print("\nSearching raw/cleaned lifestyle dataset...")
lifestyle_raw_path = find_file(BASE_DIR, [
    "lifestyle_cleaned.csv",
    "heart_2022_no_nans.csv",
    "lifestyle_dataset.csv"
])

if lifestyle_raw_path is None:
    raise FileNotFoundError(
        "Could not find raw/cleaned lifestyle CSV.\n"
        "Expected one of: lifestyle_cleaned.csv, heart_2022_no_nans.csv, lifestyle_dataset.csv"
    )

print("Lifestyle raw file found:", lifestyle_raw_path)

lifestyle_raw = pd.read_csv(lifestyle_raw_path)
print("[OK] Lifestyle raw shape:", lifestyle_raw.shape)

# Remove target if present
if "HadHeartAttack" in lifestyle_raw.columns:
    lifestyle_raw = lifestyle_raw.drop(columns=["HadHeartAttack"])

# Convert all object/category/bool columns to numeric category codes
for col in lifestyle_raw.columns:
    if lifestyle_raw[col].dtype == "object" or str(lifestyle_raw[col].dtype) == "category":
        lifestyle_raw[col] = lifestyle_raw[col].astype("category").cat.codes
    elif lifestyle_raw[col].dtype == "bool":
        lifestyle_raw[col] = lifestyle_raw[col].astype(int)

# Model expected columns
expected_lifestyle_features = list(lifestyle_model.feature_names_)
print("[OK] Lifestyle model expects", len(expected_lifestyle_features), "features")
print("Expected lifestyle features:")
print(expected_lifestyle_features)

missing_cols = [col for col in expected_lifestyle_features if col not in lifestyle_raw.columns]
if missing_cols:
    raise ValueError(f"Missing expected lifestyle columns: {missing_cols}")

lifestyle_raw = lifestyle_raw[expected_lifestyle_features]
print("[OK] Lifestyle raw aligned shape:", lifestyle_raw.shape)

# Ensure all columns are numeric
for col in lifestyle_raw.columns:
    lifestyle_raw[col] = pd.to_numeric(lifestyle_raw[col], errors="coerce")

# Fill any NaN created during conversion
lifestyle_raw = lifestyle_raw.fillna(0)

# =========================================================
# MATCH SAMPLE SIZE
# =========================================================
n = min(len(clinical_test), len(lifestyle_raw), 10)

if n == 0:
    raise ValueError("One of the datasets is empty.")

clinical_sample = clinical_test.iloc[:n].copy()
lifestyle_sample = lifestyle_raw.iloc[:n].copy()

print(f"\nUsing {n} samples for debug testing...")

# =========================================================
# PREDICT
# =========================================================
print("\nGenerating probabilities...")

clinical_prob = clinical_model.predict_proba(clinical_sample)[:, 1]
lifestyle_prob = lifestyle_model.predict_proba(lifestyle_sample)[:, 1]

# =========================================================
# FUSION
# =========================================================
clinical_weight = 0.5
lifestyle_weight = 0.5
threshold = 0.5

fusion_prob = (clinical_weight * clinical_prob) + (lifestyle_weight * lifestyle_prob)
fusion_pred = (fusion_prob >= threshold).astype(int)

# =========================================================
# RISK STRATIFICATION
# =========================================================
def get_risk_level(prob):
    if prob <= 0.30:
        return "Low Risk"
    elif prob <= 0.60:
        return "Moderate Risk"
    else:
        return "High Risk"

risk_levels = [get_risk_level(p) for p in fusion_prob]

# =========================================================
# DEBUG OUTPUT
# =========================================================
print("\n================ DEBUG OUTPUT ================\n")

for i in range(n):
    print(f"Sample {i+1}")
    print(f"Clinical probability : {clinical_prob[i]:.4f}")
    print(f"Lifestyle probability: {lifestyle_prob[i]:.4f}")
    print(f"Fusion probability   : {fusion_prob[i]:.4f}")
    print(f"Final prediction     : {fusion_pred[i]}")
    print(f"Risk level           : {risk_levels[i]}")
    print("-" * 50)

# =========================================================
# SAVE RESULTS
# =========================================================
results_df = pd.DataFrame({
    "clinical_probability": clinical_prob,
    "lifestyle_probability": lifestyle_prob,
    "fusion_probability": fusion_prob,
    "final_prediction": fusion_pred,
    "risk_level": risk_levels
})

results_file = RESULTS_DIR / "debug_fusion_results.csv"
results_df.to_csv(results_file, index=False)

print("\n[OK] Debug results saved to:", results_file)
print("Done successfully.")