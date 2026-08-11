from pathlib import Path
import warnings
import re
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from multimodal_fusion import MultimodalFusionModel

try:
    import shap
except Exception:
    shap = None

try:
    from lime.lime_tabular import LimeTabularExplainer
except Exception:
    LimeTabularExplainer = None

try:
    from alibi.explainers import AnchorTabular
except Exception:
    AnchorTabular = None


CLINICAL_DATA_PATH = Path("data/processed/clinical_clean.csv")
LIFESTYLE_DATA_PATH = Path("data/processed/lifestyle_cleaned_balanced.csv")

CLINICAL_TARGET = "target"
LIFESTYLE_TARGET = "HadHeartAttack"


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


class ExplanationEngine:
    def __init__(self):
        self.fusion_model = MultimodalFusionModel()

        self.clinical_train_X, self.clinical_train_y = self._load_clinical_background()
        self.lifestyle_train_X, self.lifestyle_train_y = self._load_lifestyle_background()

        self.clinical_feature_names = self.clinical_train_X.columns.tolist()
        self.lifestyle_feature_names = self.lifestyle_train_X.columns.tolist()

        self.clinical_lime = self._build_clinical_lime()
        self.lifestyle_lime = self._build_lifestyle_lime()

        self.clinical_anchor = self._build_clinical_anchor()
        self.lifestyle_anchor = self._build_lifestyle_anchor()

    def _load_clinical_background(self):
        if not CLINICAL_DATA_PATH.exists():
            raise FileNotFoundError(f"Clinical processed file not found: {CLINICAL_DATA_PATH}")

        df = pd.read_csv(CLINICAL_DATA_PATH)
        if CLINICAL_TARGET not in df.columns:
            raise ValueError(f"Clinical target column '{CLINICAL_TARGET}' not found")

        X = df.drop(columns=[CLINICAL_TARGET]).copy()
        y = pd.to_numeric(df[CLINICAL_TARGET], errors="coerce").fillna(0).astype(int)

        for col in X.columns:
            X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0).astype(float)

        return X, y

    def _load_lifestyle_background(self):
        if not LIFESTYLE_DATA_PATH.exists():
            raise FileNotFoundError(f"Lifestyle processed file not found: {LIFESTYLE_DATA_PATH}")

        df = pd.read_csv(LIFESTYLE_DATA_PATH)
        if LIFESTYLE_TARGET not in df.columns:
            raise ValueError(f"Lifestyle target column '{LIFESTYLE_TARGET}' not found")

        y = (
            df[LIFESTYLE_TARGET]
            .astype(str)
            .str.strip()
            .str.title()
            .map({"No": 0, "Yes": 1})
            .fillna(0)
            .astype(int)
        )

        X = df.drop(columns=[LIFESTYLE_TARGET]).copy()
        X = pd.get_dummies(X, drop_first=False)

        X.columns = [sanitize_feature_name(c) for c in X.columns]
        X.columns = make_unique_columns(X.columns)

        X = X.reindex(columns=self.fusion_model.lifestyle_features, fill_value=0).copy()

        for col in X.columns:
            X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0).astype(float)

        return X, y

    def _build_clinical_lime(self):
        if LimeTabularExplainer is None:
            return None

        sample = self.clinical_train_X.sample(
            n=min(500, len(self.clinical_train_X)),
            random_state=42
        )

        return LimeTabularExplainer(
            training_data=sample.values.astype(float),
            feature_names=sample.columns.tolist(),
            class_names=["LowRisk", "Risk"],
            mode="classification",
            discretize_continuous=True
        )

    def _build_lifestyle_lime(self):
        if LimeTabularExplainer is None:
            return None

        sample = self.lifestyle_train_X.sample(
            n=min(1000, len(self.lifestyle_train_X)),
            random_state=42
        )

        return LimeTabularExplainer(
            training_data=sample.values.astype(float),
            feature_names=sample.columns.tolist(),
            class_names=["LowRisk", "Risk"],
            mode="classification",
            discretize_continuous=True
        )

    def _build_clinical_anchor(self):
        if AnchorTabular is None:
            return None

        try:
            sample = self.clinical_train_X.sample(
                n=min(500, len(self.clinical_train_X)),
                random_state=42
            ).astype(float)

            explainer = AnchorTabular(
                predictor=lambda x: self.fusion_model.clinical_model.predict(
                    pd.DataFrame(x, columns=self.clinical_feature_names).astype(float)
                ),
                feature_names=self.clinical_feature_names
            )
            explainer.fit(sample.values, disc_perc=(25, 50, 75))
            return explainer
        except Exception:
            return None

    def _build_lifestyle_anchor(self):
        if AnchorTabular is None:
            return None

        try:
            sample = self.lifestyle_train_X.sample(
                n=min(800, len(self.lifestyle_train_X)),
                random_state=42
            ).astype(float)

            explainer = AnchorTabular(
                predictor=lambda x: self.fusion_model.lifestyle_model.predict(
                    pd.DataFrame(x, columns=self.lifestyle_feature_names).astype(float)
                ),
                feature_names=self.lifestyle_feature_names
            )
            explainer.fit(sample.values, disc_perc=(25, 50, 75))
            return explainer
        except Exception:
            return None

    def _top_signed_features(self, feature_names, feature_values, shap_values, top_n=5):
        items = []
        for f, v, s in zip(feature_names, feature_values, shap_values):
            items.append({
                "feature": str(f),
                "value": float(v),
                "impact": float(s),
                "direction": "increased" if float(s) >= 0 else "reduced",
                "abs_impact": abs(float(s))
            })

        items = sorted(items, key=lambda x: x["abs_impact"], reverse=True)
        return items[:top_n]

    def _shap_explain_clinical(self, clinical_df: pd.DataFrame):
        if shap is None:
            return {
                "available": False,
                "top_features": [],
                "summary": "Clinical SHAP is not available."
            }

        try:
            model = self.fusion_model.clinical_model
            background = self.clinical_train_X.sample(
                n=min(300, len(self.clinical_train_X)),
                random_state=42
            ).astype(float)

            clinical_df = clinical_df.astype(float)

            explainer = shap.LinearExplainer(model, background)
            shap_values = explainer.shap_values(clinical_df)

            if isinstance(shap_values, list):
                shap_values = shap_values[0]

            row_shap = np.array(shap_values)[0]
            row_vals = clinical_df.iloc[0].values

            top = self._top_signed_features(
                clinical_df.columns.tolist(),
                row_vals,
                row_shap,
                top_n=5
            )

            summary = self._build_shap_summary("clinical", top)
            return {
                "available": True,
                "top_features": top,
                "summary": summary
            }
        except Exception:
            return {
                "available": False,
                "top_features": [],
                "summary": "Clinical SHAP could not be generated for this patient."
            }

    def _shap_explain_lifestyle(self, lifestyle_df: pd.DataFrame):
        if shap is None:
            return {
                "available": False,
                "top_features": [],
                "summary": "Lifestyle SHAP is not available."
            }

        try:
            model = self.fusion_model.lifestyle_model
            bg = self.lifestyle_train_X.sample(
                n=min(120, len(self.lifestyle_train_X)),
                random_state=42
            ).astype(float)

            lifestyle_df = lifestyle_df.astype(float)

            predict_fn = lambda x: model.predict_proba(
                pd.DataFrame(x, columns=self.lifestyle_feature_names).astype(float)
            )[:, 1]

            explainer = shap.KernelExplainer(predict_fn, bg.values)
            shap_values = explainer.shap_values(lifestyle_df.values, nsamples=100)

            if isinstance(shap_values, list):
                row_shap = np.array(shap_values[0])[0]
            else:
                row_shap = np.array(shap_values)[0]

            row_vals = lifestyle_df.iloc[0].values

            top = self._top_signed_features(
                lifestyle_df.columns.tolist(),
                row_vals,
                row_shap,
                top_n=5
            )

            summary = self._build_shap_summary("lifestyle", top)
            return {
                "available": True,
                "top_features": top,
                "summary": summary
            }
        except Exception:
            return {
                "available": False,
                "top_features": [],
                "summary": "Lifestyle SHAP could not be generated for this patient."
            }

    def _lime_explain(self, explainer, model, input_df: pd.DataFrame, feature_names, prefix: str):
        if explainer is None:
            return {
                "available": False,
                "weights": [],
                "summary": f"{prefix} LIME is not available."
            }

        try:
            input_df = input_df.astype(float)

            exp = explainer.explain_instance(
                data_row=input_df.iloc[0].values,
                predict_fn=lambda x: model.predict_proba(
                    pd.DataFrame(x, columns=feature_names).astype(float)
                ),
                num_features=5
            )

            weights = exp.as_list()
            summary = self._build_lime_summary(weights)

            return {
                "available": True,
                "weights": weights,
                "summary": summary
            }
        except Exception:
            return {
                "available": False,
                "weights": [],
                "summary": f"{prefix} LIME could not be generated for this patient."
            }

    def _anchor_explain(self, anchor_explainer, input_df: pd.DataFrame, prefix: str):
        if anchor_explainer is None:
            return {
                "available": False,
                "rules": [],
                "precision": None,
                "coverage": None,
                "summary": f"{prefix} Anchor is not available."
            }

        try:
            input_df = input_df.astype(float)
            exp = anchor_explainer.explain(input_df.iloc[0].values, threshold=0.90)
            rules = exp.anchor if hasattr(exp, "anchor") else []
            precision = float(exp.precision) if hasattr(exp, "precision") else None
            coverage = float(exp.coverage) if hasattr(exp, "coverage") else None

            summary = self._build_anchor_summary(prefix, rules, precision, coverage)

            return {
                "available": True,
                "rules": rules,
                "precision": precision,
                "coverage": coverage,
                "summary": summary
            }
        except Exception:
            return {
                "available": False,
                "rules": [],
                "precision": None,
                "coverage": None,
                "summary": f"{prefix} Anchor could not be generated for this patient."
            }

    def _clean_feature_text(self, text: str) -> str:
        text = str(text).replace("_", " ")
        text = text.replace(">", " > ").replace("<", " < ").replace("=", " = ")
        return " ".join(text.split())

    def _build_shap_summary(self, prefix: str, top_features):
        if not top_features:
            return f"No {prefix} SHAP drivers were identified."

        parts = []
        for item in top_features[:3]:
            fname = self._clean_feature_text(item["feature"])
            direction = item["direction"]
            parts.append(f"{fname} {direction} risk")

        return f"The main {prefix} SHAP drivers indicate that " + ", ".join(parts) + "."

    def _build_lime_summary(self, weights):
        if not weights:
            return "No LIME explanation could be generated."

        parts = []
        for feat, wt in weights[:3]:
            direction = "increased" if wt >= 0 else "reduced"
            parts.append(f"{self._clean_feature_text(feat)} {direction} risk")

        return "LIME suggests that " + ", ".join(parts) + "."

    def _build_anchor_summary(self, prefix: str, rules, precision, coverage):
        if not rules:
            return f"No strong {prefix} Anchor rule was found for this patient."

        rule_text = "; ".join([self._clean_feature_text(r) for r in rules[:4]])

        if precision is not None and coverage is not None:
            return (
                f"The {prefix} Anchor explanation identified stable rule conditions: {rule_text}. "
                f"Precision={round(precision, 3)}, Coverage={round(coverage, 3)}."
            )

        return f"The {prefix} Anchor explanation identified stable rule conditions: {rule_text}."

    def _build_overall_summary(self, fusion_result, risk_result, clinical_shap, lifestyle_shap):
        final_stage = fusion_result.get("final_stage", "Low")
        clinical_stage = fusion_result.get("clinical_stage", "Low")
        lifestyle_stage = fusion_result.get("lifestyle_stage", "Low")
        priority = risk_result.get("priority_level", "Routine")

        c_text = clinical_shap.get("summary", "Clinical explanation unavailable.")
        l_text = lifestyle_shap.get("summary", "Lifestyle explanation unavailable.")

        return (
            f"The clinical branch assessed {clinical_stage} risk, while the lifestyle branch assessed {lifestyle_stage} risk. "
            f"After hybrid fusion, the final patient risk level is {final_stage} with {priority} priority. "
            f"Clinical explanation: {c_text} "
            f"Lifestyle explanation: {l_text}"
        )

    def explain(self, clinical_input: dict, lifestyle_input: dict, fusion_result: dict, risk_result: dict):
        clinical_df = self.fusion_model.prepare_clinical_input(clinical_input).astype(float)
        lifestyle_df = self.fusion_model.prepare_lifestyle_input(lifestyle_input).astype(float)

        clinical_shap = self._shap_explain_clinical(clinical_df)
        lifestyle_shap = self._shap_explain_lifestyle(lifestyle_df)

        clinical_lime = self._lime_explain(
            self.clinical_lime,
            self.fusion_model.clinical_model,
            clinical_df,
            self.clinical_feature_names,
            "Clinical"
        )

        lifestyle_lime = self._lime_explain(
            self.lifestyle_lime,
            self.fusion_model.lifestyle_model,
            lifestyle_df,
            self.lifestyle_feature_names,
            "Lifestyle"
        )

        clinical_anchor = self._anchor_explain(self.clinical_anchor, clinical_df, "Clinical")
        lifestyle_anchor = self._anchor_explain(self.lifestyle_anchor, lifestyle_df, "Lifestyle")

        overall_summary = self._build_overall_summary(
            fusion_result=fusion_result,
            risk_result=risk_result,
            clinical_shap=clinical_shap,
            lifestyle_shap=lifestyle_shap
        )

        return {
            "clinical_shap_summary": clinical_shap["summary"],
            "lifestyle_shap_summary": lifestyle_shap["summary"],
            "clinical_shap_top_features": clinical_shap["top_features"],
            "lifestyle_shap_top_features": lifestyle_shap["top_features"],
            "clinical_lime_summary": clinical_lime["summary"],
            "lifestyle_lime_summary": lifestyle_lime["summary"],
            "clinical_lime_weights": clinical_lime["weights"],
            "lifestyle_lime_weights": lifestyle_lime["weights"],
            "clinical_anchor_summary": clinical_anchor["summary"],
            "lifestyle_anchor_summary": lifestyle_anchor["summary"],
            "clinical_anchor_rules": clinical_anchor["rules"],
            "lifestyle_anchor_rules": lifestyle_anchor["rules"],
            "overall_explanation_summary": overall_summary
        }


if __name__ == "__main__":
    from risk_stratification import RiskStratificationEngine

    fusion_model = MultimodalFusionModel()
    risk_engine = RiskStratificationEngine()
    explanation_engine = ExplanationEngine()

    clinical_input = {
        "sex": 1,
        "age": 58,
        "Smkr": 1,
        "oldpeak": 2.1,
        "fbs": 1,
        "cp": 2,
        "restecg": 1,
        "exang": 1,
        "chol": 250,
        "trestbps": 150,
        "diaBP": 95,
        "BMI": 31.0,
        "heartRate": 110,
        "glucose": 175
    }

    lifestyle_input = {
        "State": "California",
        "Sex": "Male",
        "GeneralHealth": "Fair",
        "PhysicalHealthDays": 10,
        "MentalHealthDays": 5,
        "LastCheckupTime": "Within past year",
        "PhysicalActivities": "No",
        "SleepHours": 5,
        "RemovedTeeth": "6 or more, but not all",
        "HadAngina": "Yes",
        "HadStroke": "No",
        "HadAsthma": "No",
        "HadSkinCancer": "No",
        "HadCOPD": "No",
        "HadDepressiveDisorder": "No",
        "HadKidneyDisease": "No",
        "HadArthritis": "No",
        "HadDiabetes": "Yes",
        "DeafOrHardOfHearing": "No",
        "BlindOrVisionDifficulty": "No",
        "DifficultyConcentrating": "No",
        "DifficultyWalking": "Yes",
        "DifficultyDressingBathing": "No",
        "DifficultyErrands": "No",
        "SmokerStatus": "Current smoker - every day",
        "ECigaretteUsage": "Not at all",
        "ChestScan": "No",
        "RaceEthnicityCategory": "White only, Non-Hispanic",
        "AgeCategory": "Age 55 to 59",
        "HeightInMeters": 1.72,
        "WeightInKilograms": 92.0,
        "BMI": 31.1,
        "AlcoholDrinkers": "No",
        "HIVTesting": "No",
        "FluVaxLast12": "No",
        "PneumoVaxEver": "No",
        "TetanusLast10Tdap": "No",
        "HighRiskLastYear": "No",
        "CovidPos": "No"
    }

    fusion_result = fusion_model.predict(clinical_input, lifestyle_input)
    risk_result = risk_engine.stratify(clinical_input, lifestyle_input, fusion_result)
    explanation_result = explanation_engine.explain(
        clinical_input=clinical_input,
        lifestyle_input=lifestyle_input,
        fusion_result=fusion_result,
        risk_result=risk_result
    )

    print("\n=== EXPLANATION ENGINE OUTPUT ===")
    for key, value in explanation_result.items():
        print(f"{key}: {value}")