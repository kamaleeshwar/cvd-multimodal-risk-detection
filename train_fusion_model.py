import os
import sys
import re
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# --------------------------------------------------
# PATH SETUP
# --------------------------------------------------
CURRENT_DIR = Path(__file__).resolve().parent
SRC_DIR = CURRENT_DIR / "src"
MODELS_DIR = CURRENT_DIR / "models"
DATA_DIR = CURRENT_DIR / "data"

# separate folder for trained fusion model + metrics
ENSEMBLE_FUSION_DIR = MODELS_DIR / "ensemble_fusion"
ENSEMBLE_FUSION_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_DIR = CURRENT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from multimodal_fusion import MultimodalFusionModel


# --------------------------------------------------
# HELPERS
# --------------------------------------------------
def clean_column_name(name: str) -> str:
    name = str(name).strip()
    name = re.sub(r"[^A-Za-z0-9_]+", "_", name)
    name = re.sub(r"_+", "_", name)
    name = name.strip("_")
    return name


def normalize_binary_value(value):
    if pd.isna(value):
        return 0

    if isinstance(value, (int, float, np.integer, np.floating)):
        return int(float(value) > 0)

    value_str = str(value).strip().lower()

    positive_values = {
        "yes", "y", "true", "1", "present", "positive", "male",
        "current", "active", "high"
    }

    negative_values = {
        "no", "n", "false", "0", "absent", "negative", "female",
        "none", "never", "inactive", "low"
    }

    if value_str in positive_values:
        return 1
    if value_str in negative_values:
        return 0

    try:
        return int(float(value_str) > 0)
    except Exception:
        return 0


def find_csv_file(possible_names, dataset_label):
    """
    Find first matching CSV file inside data/ folder.
    """
    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"Data folder not found: {DATA_DIR}\n"
            f"Create a 'data' folder and place your datasets inside it."
        )

    for name in possible_names:
        path = DATA_DIR / name
        if path.exists():
            print(f"[INFO] Found {dataset_label} dataset: {path}")
            return path

    available_files = [p.name for p in DATA_DIR.glob("*.csv")]
    raise FileNotFoundError(
        f"Could not find {dataset_label} dataset.\n"
        f"Tried: {possible_names}\n"
        f"Available CSV files in data/: {available_files}"
    )


def detect_target_column(df, possible_targets, dataset_label):
    """
    Detect target column from a list of possible names.
    """
    for col in possible_targets:
        if col in df.columns:
            print(f"[INFO] Detected {dataset_label} target column: {col}")
            return col

    raise ValueError(
        f"No valid target column found for {dataset_label} dataset.\n"
        f"Tried: {possible_targets}\n"
        f"Available columns: {df.columns.tolist()}"
    )


# --------------------------------------------------
# CONFIG
# --------------------------------------------------
CLINICAL_CSV = find_csv_file(
    [
        "clinical.csv",
        "clinical_data.csv",
        "processed_clinical.csv",
        "clinical_dataset.csv",
        "heart.csv"
    ],
    dataset_label="clinical"
)

LIFESTYLE_CSV = find_csv_file(
    [
        "lifestyle.csv",
        "lifestyle_data.csv",
        "processed_lifestyle.csv",
        "lifestyle_dataset.csv",
        "heart_lifestyle.csv"
    ],
    dataset_label="lifestyle"
)

FUSION_MODEL_SAVE_PATH = ENSEMBLE_FUSION_DIR / "fusion_meta_model.pkl"
FUSION_RESULTS_SAVE_PATH = ENSEMBLE_FUSION_DIR / "fusion_metrics.csv"

# tuned threshold for slightly better accuracy / precision balance
PREDICTION_THRESHOLD = 0.60


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------
def load_data():
    clinical_df = pd.read_csv(CLINICAL_CSV)
    lifestyle_df = pd.read_csv(LIFESTYLE_CSV)

    clinical_target = detect_target_column(
        clinical_df,
        ["target", "Target", "label", "Label"],
        dataset_label="clinical"
    )

    lifestyle_target = detect_target_column(
        lifestyle_df,
        ["HadHeartAttack", "HeartDisease", "target", "Target", "label", "Label"],
        dataset_label="lifestyle"
    )

    return clinical_df, lifestyle_df, clinical_target, lifestyle_target


# --------------------------------------------------
# PREPARE ALIGNED DATA
# NOTE:
# This does NOT create true patient-level multimodal data.
# It only creates same-length aligned samples for experimentation.
# --------------------------------------------------
def prepare_aligned_samples(clinical_df, lifestyle_df, clinical_target, lifestyle_target, random_state=42):
    clinical_df = clinical_df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    lifestyle_df = lifestyle_df.sample(frac=1, random_state=random_state).reset_index(drop=True)

    min_len = min(len(clinical_df), len(lifestyle_df))
    clinical_df = clinical_df.iloc[:min_len].copy()
    lifestyle_df = lifestyle_df.iloc[:min_len].copy()

    # Use clinical target as final label for this experiment
    y = clinical_df[clinical_target].astype(int).values

    clinical_X = clinical_df.drop(columns=[clinical_target]).copy()

    # lifestyle features only, keep target out of features if present
    if lifestyle_target in lifestyle_df.columns:
        lifestyle_X = lifestyle_df.drop(columns=[lifestyle_target]).copy()
    else:
        lifestyle_X = lifestyle_df.copy()

    return clinical_X, lifestyle_X, y


# --------------------------------------------------
# BUILD META FEATURES FROM EXISTING BRANCH MODELS
# --------------------------------------------------
def build_meta_features(clinical_X, lifestyle_X):
    fusion_helper = MultimodalFusionModel()
    meta_rows = []

    for i in range(len(clinical_X)):
        clinical_input = clinical_X.iloc[i].to_dict()
        lifestyle_input = lifestyle_X.iloc[i].to_dict()

        branch = fusion_helper.predict_branch_scores(clinical_input, lifestyle_input)
        severity_info = fusion_helper.calculate_clinical_severity(clinical_input)

        clinical_prob = float(branch["clinical_prob"])
        lifestyle_prob = float(branch["lifestyle_prob"])
        severity_count = int(severity_info["severity_count"])

        high_override_flag = int(clinical_prob >= 0.72 or severity_count >= 4)
        moderate_override_flag = int(
            (0.58 <= clinical_prob < 0.72) or (2 <= severity_count < 4)
        )

        base_fusion_score = (
            fusion_helper.clinical_weight * clinical_prob +
            fusion_helper.lifestyle_weight * lifestyle_prob
        )

        meta_rows.append({
            "clinical_prob": clinical_prob,
            "lifestyle_prob": lifestyle_prob,
            "base_fusion_score": base_fusion_score,
            "severity_count": severity_count,
            "high_override_flag": high_override_flag,
            "moderate_override_flag": moderate_override_flag
        })

    meta_df = pd.DataFrame(meta_rows)
    return meta_df


# --------------------------------------------------
# TRAIN + EVALUATE META FUSION MODEL
# --------------------------------------------------
def train_and_evaluate():
    print("Loading datasets...")
    clinical_df, lifestyle_df, clinical_target, lifestyle_target = load_data()

    print("Preparing aligned samples...")
    clinical_X, lifestyle_X, y = prepare_aligned_samples(
        clinical_df=clinical_df,
        lifestyle_df=lifestyle_df,
        clinical_target=clinical_target,
        lifestyle_target=lifestyle_target
    )

    print("Building fusion meta-features from existing branch models...")
    X_meta = build_meta_features(clinical_X, lifestyle_X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_meta,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("Training fusion meta-model...")
    fusion_model = LogisticRegression(
        max_iter=1000,
        random_state=42
    )
    fusion_model.fit(X_train, y_train)

    y_prob = fusion_model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= PREDICTION_THRESHOLD).astype(int)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_prob)

    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, zero_division=0)

    print("\n=== TRAINED FUSION META-MODEL METRICS ===")
    print(f"Threshold: {PREDICTION_THRESHOLD:.2f}")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-Score : {f1:.4f}")
    print(f"ROC-AUC  : {roc_auc:.4f}")

    print("\n=== CONFUSION MATRIX ===")
    print(cm)

    print("\n=== CLASSIFICATION REPORT ===")
    print(report)

    metrics_df = pd.DataFrame([{
        "Threshold": PREDICTION_THRESHOLD,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "ROC_AUC": roc_auc
    }])
    metrics_df.to_csv(FUSION_RESULTS_SAVE_PATH, index=False)

    joblib.dump(fusion_model, FUSION_MODEL_SAVE_PATH)

    print(f"\nSaved metrics to: {FUSION_RESULTS_SAVE_PATH}")
    print(f"Saved trained fusion model to: {FUSION_MODEL_SAVE_PATH}")


if __name__ == "__main__":
    train_and_evaluate()