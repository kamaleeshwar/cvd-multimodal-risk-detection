from pathlib import Path
import re
import joblib
import pandas as pd
import numpy as np


MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CLINICAL_MODEL_PATH = MODELS_DIR / "clinical_ensemble_model.pkl"
CLINICAL_FEATURES_PATH = MODELS_DIR / "clinical_ensemble_model_features.pkl"

LIFESTYLE_MODEL_PATH = MODELS_DIR / "lifestyle_ensemble_model.pkl"
LIFESTYLE_FEATURES_PATH = MODELS_DIR / "lifestyle_ensemble_model_features.pkl"

MULTIMODAL_CONFIG_PATH = MODELS_DIR / "multimodal_fusion_model.pkl"
MULTIMODAL_RESULT_PATH = RESULTS_DIR / "fusion_risk_results.csv"

FUSION_WEIGHTS = {
    "clinical": 0.35,
    "lifestyle": 0.65
}

RISK_THRESHOLDS = {
    "low_max": 0.35,
    "moderate_max": 0.70
}

CLINICAL_OVERRIDE = {
    "high_probability_threshold": 0.72,
    "moderate_probability_threshold": 0.58,
    "force_high_min_score": 0.78,
    "force_moderate_min_score": 0.56
}


def clean_column_name(name: str) -> str:
    name = str(name).strip()
    name = re.sub(r"[^A-Za-z0-9_]+", "_", name)
    name = re.sub(r"_+", "_", name)
    name = name.strip("_")
    return name


def safe_float(value, default=0.0):
    try:
        if pd.isna(value):
            return default
        return float(value)
    except Exception:
        return default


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


class MultimodalFusionModel:
    def __init__(
        self,
        clinical_model_path=CLINICAL_MODEL_PATH,
        clinical_features_path=CLINICAL_FEATURES_PATH,
        lifestyle_model_path=LIFESTYLE_MODEL_PATH,
        lifestyle_features_path=LIFESTYLE_FEATURES_PATH,
        clinical_weight=FUSION_WEIGHTS["clinical"],
        lifestyle_weight=FUSION_WEIGHTS["lifestyle"]
    ):
        self.clinical_model_path = Path(clinical_model_path)
        self.clinical_features_path = Path(clinical_features_path)
        self.lifestyle_model_path = Path(lifestyle_model_path)
        self.lifestyle_features_path = Path(lifestyle_features_path)

        self.clinical_weight = clinical_weight
        self.lifestyle_weight = lifestyle_weight

        self.clinical_model = None
        self.lifestyle_model = None
        self.clinical_features = None
        self.lifestyle_features = None

        self._normalize_weights()
        self.load_models()

    def _normalize_weights(self):
        total = float(self.clinical_weight + self.lifestyle_weight)
        if total <= 0:
            raise ValueError("Fusion weights must be greater than 0")
        self.clinical_weight = self.clinical_weight / total
        self.lifestyle_weight = self.lifestyle_weight / total

    def load_models(self):
        required_files = [
            self.clinical_model_path,
            self.clinical_features_path,
            self.lifestyle_model_path,
            self.lifestyle_features_path
        ]

        missing_files = [str(p) for p in required_files if not p.exists()]
        if missing_files:
            raise FileNotFoundError(
                "Missing required files:\n" + "\n".join(missing_files)
            )

        self.clinical_model = joblib.load(self.clinical_model_path)
        self.clinical_features = joblib.load(self.clinical_features_path)

        self.lifestyle_model = joblib.load(self.lifestyle_model_path)
        self.lifestyle_features = joblib.load(self.lifestyle_features_path)

        if not isinstance(self.clinical_features, list) or len(self.clinical_features) == 0:
            raise ValueError("Clinical feature list is invalid")

        if not isinstance(self.lifestyle_features, list) or len(self.lifestyle_features) == 0:
            raise ValueError("Lifestyle feature list is invalid")

    def prepare_clinical_input(self, clinical_input):
        if isinstance(clinical_input, dict):
            df = pd.DataFrame([clinical_input])
        elif isinstance(clinical_input, pd.DataFrame):
            df = clinical_input.copy()
        else:
            raise TypeError("clinical_input must be dict or pandas DataFrame")

        df.columns = [str(c).strip() for c in df.columns]

        for col in self.clinical_features:
            if col not in df.columns:
                df[col] = 0

        df = df[self.clinical_features].copy()

        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

        return df

    def prepare_lifestyle_input(self, lifestyle_input):
        if isinstance(lifestyle_input, dict):
            df = pd.DataFrame([lifestyle_input])
        elif isinstance(lifestyle_input, pd.DataFrame):
            df = lifestyle_input.copy()
        else:
            raise TypeError("lifestyle_input must be dict or pandas DataFrame")

        df.columns = [str(c).strip() for c in df.columns]

        removable_targets = {"HadHeartAttack", "hadheartattack", "target"}
        removable_columns = [c for c in df.columns if str(c).strip() in removable_targets]
        if removable_columns:
            df = df.drop(columns=removable_columns)

        for col in df.columns:
            if df[col].dtype == "object":
                df[col] = df[col].astype(str).str.strip()

        df = pd.get_dummies(df, drop_first=False)
        df.columns = [clean_column_name(c) for c in df.columns]

        if len(set(df.columns)) != len(df.columns):
            seen = {}
            updated_cols = []
            for col in df.columns:
                if col not in seen:
                    seen[col] = 0
                    updated_cols.append(col)
                else:
                    seen[col] += 1
                    updated_cols.append(f"{col}_{seen[col]}")
            df.columns = updated_cols

        df = df.reindex(columns=self.lifestyle_features, fill_value=0).copy()

        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

        return df

    def predict_branch_scores(self, clinical_input, lifestyle_input):
        X_clinical = self.prepare_clinical_input(clinical_input)
        X_lifestyle = self.prepare_lifestyle_input(lifestyle_input)

        clinical_prob = float(self.clinical_model.predict_proba(X_clinical)[0, 1])
        lifestyle_prob = float(self.lifestyle_model.predict_proba(X_lifestyle)[0, 1])

        clinical_pred = int(clinical_prob >= 0.5)
        lifestyle_pred = int(lifestyle_prob >= 0.5)

        return {
            "clinical_input_prepared": X_clinical,
            "lifestyle_input_prepared": X_lifestyle,
            "clinical_prob": clinical_prob,
            "lifestyle_prob": lifestyle_prob,
            "clinical_pred": clinical_pred,
            "lifestyle_pred": lifestyle_pred
        }

    def calculate_clinical_severity(self, clinical_input):
        if isinstance(clinical_input, pd.DataFrame):
            row = clinical_input.iloc[0].to_dict()
        elif isinstance(clinical_input, dict):
            row = clinical_input
        else:
            row = {}

        age = safe_float(row.get("age", 0))
        oldpeak = safe_float(row.get("oldpeak", 0))
        chol = safe_float(row.get("chol", 0))
        trestbps = safe_float(row.get("trestbps", 0))
        dia_bp = safe_float(row.get("diaBP", 0))
        bmi = safe_float(row.get("BMI", 0))
        heart_rate = safe_float(row.get("heartRate", 0))
        glucose = safe_float(row.get("glucose", 0))

        smkr = normalize_binary_value(row.get("Smkr", 0))
        fbs = normalize_binary_value(row.get("fbs", 0))
        exang = normalize_binary_value(row.get("exang", 0))

        severity_flags = {
            "age_risk": int(age >= 60),
            "oldpeak_risk": int(oldpeak >= 2.0),
            "cholesterol_risk": int(chol >= 280),
            "systolic_bp_risk": int(trestbps >= 160),
            "diastolic_bp_risk": int(dia_bp >= 100),
            "bmi_risk": int(bmi >= 35),
            "heart_rate_risk": int(heart_rate >= 110),
            "glucose_risk": int(glucose >= 180),
            "smoking_risk": int(smkr == 1),
            "fasting_sugar_risk": int(fbs == 1),
            "exercise_angina_risk": int(exang == 1)
        }

        severity_count = int(sum(severity_flags.values()))

        return {
            "severity_flags": severity_flags,
            "severity_count": severity_count
        }

    def apply_fusion_logic(self, clinical_prob, lifestyle_prob, clinical_input=None):
        base_fusion_score = (
            self.clinical_weight * clinical_prob +
            self.lifestyle_weight * lifestyle_prob
        )

        severity_info = self.calculate_clinical_severity(clinical_input or {})
        severity_count = severity_info["severity_count"]

        final_score = base_fusion_score
        override_reason = None

        if clinical_prob >= CLINICAL_OVERRIDE["high_probability_threshold"]:
            final_score = max(final_score, CLINICAL_OVERRIDE["force_high_min_score"])
            override_reason = "clinical_probability_high_override"
        elif clinical_prob >= CLINICAL_OVERRIDE["moderate_probability_threshold"]:
            final_score = max(final_score, CLINICAL_OVERRIDE["force_moderate_min_score"])
            override_reason = "clinical_probability_moderate_override"

        if severity_count >= 4:
            final_score = max(final_score, 0.76)
            override_reason = "clinical_severity_high_override"
        elif severity_count >= 2:
            final_score = max(final_score, 0.58)
            if override_reason is None:
                override_reason = "clinical_severity_moderate_override"

        final_score = float(min(max(final_score, 0.0), 1.0))

        return {
            "base_fusion_score": float(base_fusion_score),
            "final_fusion_score": final_score,
            "override_reason": override_reason,
            "severity_info": severity_info
        }

    def map_risk_level(self, score):
        score = float(score)

        if score <= RISK_THRESHOLDS["low_max"]:
            return "Low"
        elif score <= RISK_THRESHOLDS["moderate_max"]:
            return "Moderate"
        return "High"

    def map_priority_level(self, risk_level, score):
        if risk_level == "High":
            if score >= 0.85:
                return "Urgent"
            return "High"
        if risk_level == "Moderate":
            return "Medium"
        return "Routine"

    def predict(self, clinical_input, lifestyle_input):
        branch_scores = self.predict_branch_scores(clinical_input, lifestyle_input)

        fusion_result = self.apply_fusion_logic(
            clinical_prob=branch_scores["clinical_prob"],
            lifestyle_prob=branch_scores["lifestyle_prob"],
            clinical_input=clinical_input
        )

        final_score = fusion_result["final_fusion_score"]
        risk_level = self.map_risk_level(final_score)
        priority_level = self.map_priority_level(risk_level, final_score)
        final_prediction = int(final_score >= 0.5)

        result = {
            "Clinical_Risk": round(branch_scores["clinical_prob"], 4),
            "Lifestyle_Risk": round(branch_scores["lifestyle_prob"], 4),
            "Clinical_Risk_Normalized": round(branch_scores["clinical_prob"] * 100, 2),
            "Lifestyle_Risk_Normalized": round(branch_scores["lifestyle_prob"] * 100, 2),
            "Clinical_Prediction": branch_scores["clinical_pred"],
            "Lifestyle_Prediction": branch_scores["lifestyle_pred"],
            "Base_Fusion_Score": round(fusion_result["base_fusion_score"], 4),
            "Final_Fusion_Risk": round(final_score, 4),
            "Final_Fusion_Risk_Percent": round(final_score * 100, 2),
            "Risk_Level": risk_level,
            "Priority_Level": priority_level,
            "Final_Prediction": final_prediction,
            "Override_Reason": fusion_result["override_reason"],
            "Clinical_Severity_Count": fusion_result["severity_info"]["severity_count"],
            "Clinical_Severity_Flags": fusion_result["severity_info"]["severity_flags"]
        }

        return result

    def save_configuration(self, save_path=MULTIMODAL_CONFIG_PATH):
        bundle = {
            "clinical_model_path": str(self.clinical_model_path),
            "clinical_features_path": str(self.clinical_features_path),
            "lifestyle_model_path": str(self.lifestyle_model_path),
            "lifestyle_features_path": str(self.lifestyle_features_path),
            "clinical_weight": self.clinical_weight,
            "lifestyle_weight": self.lifestyle_weight,
            "risk_thresholds": RISK_THRESHOLDS,
            "clinical_override": CLINICAL_OVERRIDE
        }
        joblib.dump(bundle, save_path)
        return save_path


def save_prediction_result(result, output_path=MULTIMODAL_RESULT_PATH):
    df = pd.DataFrame([result])
    df.to_csv(output_path, index=False)
    return output_path


def build_sample_inputs():
    clinical_sample = {
        "sex": 1,
        "age": 58,
        "Smkr": 1,
        "oldpeak": 2.4,
        "fbs": 1,
        "cp": 3,
        "restecg": 1,
        "exang": 1,
        "chol": 290,
        "trestbps": 165,
        "diaBP": 102,
        "BMI": 33.8,
        "heartRate": 112,
        "glucose": 186
    }

    lifestyle_sample = {
        "Sex": "Male",
        "AgeCategory": "Age 55 to 59",
        "GeneralHealth": "Fair",
        "PhysicalActivities": "No",
        "SleepHours": 5,
        "HadDiabetes": "Yes",
        "SmokerStatus": "Current smoker - now smokes every day",
        "AlcoholDrinkers": "Yes",
        "HadStroke": "No",
        "HadAngina": "Yes",
        "HadAsthma": "No",
        "HadSkinCancer": "No",
        "HadCOPD": "No",
        "HadDepressiveDisorder": "No",
        "HadKidneyDisease": "No",
        "HadArthritis": "No",
        "BMI": 33.8,
        "HeightInMeters": 1.70,
        "WeightInKilograms": 97.5
    }

    return clinical_sample, lifestyle_sample


def main():
    print("Creating Multimodal Fusion Model...")
    fusion_model = MultimodalFusionModel()

    config_path = fusion_model.save_configuration()
    print(f"Fusion configuration saved to: {config_path}")

    clinical_sample, lifestyle_sample = build_sample_inputs()
    result = fusion_model.predict(clinical_sample, lifestyle_sample)

    print("\n=== MULTIMODAL FUSION OUTPUT ===")
    for key, value in result.items():
        print(f"{key}: {value}")

    output_path = save_prediction_result(result)
    print(f"\nSaved fusion result to: {output_path}")


if __name__ == "__main__":
    main()