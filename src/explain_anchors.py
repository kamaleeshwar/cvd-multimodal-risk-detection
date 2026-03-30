from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
import joblib

from alibi.explainers import AnchorTabular
from multimodal_fusion import MultimodalFusionModel, build_sample_inputs


warnings.filterwarnings("ignore")


MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")
ANCHOR_DIR = RESULTS_DIR / "anchors"
ANCHOR_DIR.mkdir(parents=True, exist_ok=True)

CLINICAL_TEST_PATH = MODELS_DIR / "clinical_test_data.pkl"
LIFESTYLE_TEST_PATH = MODELS_DIR / "lifestyle_test_data.pkl"


CLINICAL_FEATURE_LABELS = {
    "sex": "sex",
    "age": "age",
    "Smkr": "smoking habit",
    "oldpeak": "stress-related ECG change",
    "fbs": "fasting blood sugar",
    "cp": "chest pain pattern",
    "restecg": "resting ECG result",
    "exang": "exercise-related chest discomfort",
    "chol": "cholesterol",
    "trestbps": "systolic blood pressure",
    "diaBP": "diastolic blood pressure",
    "BMI": "body weight status",
    "heartRate": "heart rate",
    "glucose": "blood glucose"
}

LIFESTYLE_FEATURE_KEYWORDS = {
    "GeneralHealth": "general health status",
    "PhysicalActivities": "physical activity pattern",
    "SleepHours": "sleep duration",
    "SmokerStatus": "smoking habit",
    "HadDiabetes": "diabetes history",
    "AlcoholDrinkers": "alcohol intake",
    "HadAngina": "history of angina",
    "HadStroke": "history of stroke",
    "HadKidneyDisease": "kidney disease history",
    "HadArthritis": "arthritis history",
    "HadCOPD": "COPD history",
    "HadAsthma": "asthma history",
    "HadDepressiveDisorder": "mental health history",
    "BMI": "body weight status",
    "AgeCategory": "age group",
    "Sex": "sex"
}

LIFESTYLE_EXCLUDED_BASES = {
    "HeightInMeters",
    "WeightInKilograms"
}


def ensure_dataframe_row(x):
    if isinstance(x, pd.DataFrame):
        return x.iloc[[0]].copy()
    if isinstance(x, pd.Series):
        return pd.DataFrame([x.to_dict()])
    if isinstance(x, dict):
        return pd.DataFrame([x])
    raise TypeError("Input must be dict, Series, or DataFrame")


def force_numeric_dataframe(df, columns=None):
    df = df.copy()

    if columns is not None:
        for col in columns:
            if col not in df.columns:
                df[col] = 0
        df = df.reindex(columns=columns, fill_value=0)

    for col in df.columns:
        if pd.api.types.is_bool_dtype(df[col]):
            df[col] = df[col].astype(int)
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    return df.astype(float)


def load_background_from_bundle(bundle_path, feature_names, max_samples=500):
    if bundle_path.exists():
        bundle = joblib.load(bundle_path)
        if isinstance(bundle, dict) and "X_test" in bundle:
            X_test = bundle["X_test"]
            if isinstance(X_test, pd.DataFrame) and not X_test.empty:
                X_test = force_numeric_dataframe(X_test, columns=feature_names)
                if len(X_test) > max_samples:
                    X_test = X_test.sample(n=max_samples, random_state=42)
                return X_test.reset_index(drop=True)

    return pd.DataFrame(
        np.zeros((10, len(feature_names)), dtype=float),
        columns=feature_names
    )


def split_one_hot_feature(feature_name):
    if "_" not in feature_name:
        return None, None
    base, value = feature_name.split("_", 1)
    return base.strip(), value.strip()


def compress_lifestyle_feature_name(feature_name, patient_value=None):
    base, value = split_one_hot_feature(feature_name)

    if base is not None:
        if base in LIFESTYLE_EXCLUDED_BASES:
            return None

        for key, label in LIFESTYLE_FEATURE_KEYWORDS.items():
            if key.lower() == base.lower():
                readable_value = value.replace("_", " ").strip()

                if patient_value is not None and float(patient_value) != 1.0:
                    return None

                if readable_value.lower() == "no":
                    return None

                return f"{label}: {readable_value}"

    if feature_name in LIFESTYLE_EXCLUDED_BASES:
        return None

    for key, label in LIFESTYLE_FEATURE_KEYWORDS.items():
        if key.lower() == feature_name.lower():
            return label

    for key, label in LIFESTYLE_FEATURE_KEYWORDS.items():
        if key.lower() in feature_name.lower():
            return label

    return None


def make_human_feature_name(modality, feature_name, patient_value=None):
    if modality == "clinical":
        if feature_name == "sex":
            return None
        return CLINICAL_FEATURE_LABELS.get(feature_name, feature_name.replace("_", " ").strip())
    return compress_lifestyle_feature_name(feature_name, patient_value=patient_value)


def patient_value_to_text(value):
    if pd.isna(value):
        return "not available"

    if isinstance(value, (np.integer, int)):
        return str(int(value))

    if isinstance(value, (np.floating, float)):
        if abs(float(value) - round(float(value))) < 1e-6:
            return str(int(round(float(value))))
        return f"{float(value):.2f}"

    return str(value)


def build_doctor_rule_line(modality, feature_name, human_name, feature_value):
    readable_value = patient_value_to_text(feature_value)

    if human_name is None:
        return None

    if modality == "clinical":
        templates = {
            "age": f"Age is {readable_value}.",
            "Smkr": "Smoking history is present.",
            "oldpeak": f"Stress-related ECG change is {readable_value}.",
            "fbs": "Fasting blood sugar flag is present.",
            "cp": f"Chest pain pattern corresponds to category {readable_value}.",
            "restecg": f"Resting ECG result corresponds to category {readable_value}.",
            "exang": "Exercise-related chest discomfort is present.",
            "chol": f"Cholesterol is {readable_value}.",
            "trestbps": f"Systolic blood pressure is {readable_value}.",
            "diaBP": f"Diastolic blood pressure is {readable_value}.",
            "BMI": f"BMI is {readable_value}.",
            "heartRate": f"Heart rate is {readable_value}.",
            "glucose": f"Blood glucose is {readable_value}."
        }
        return templates.get(feature_name, f"{human_name.capitalize()} is {readable_value}.")

    if ":" in human_name:
        return f"{human_name.capitalize()} is present."

    if feature_name == "SleepHours":
        return f"Sleep duration is {readable_value} hours."

    if feature_name == "BMI":
        return f"BMI is {readable_value}."

    return f"{human_name.capitalize()} is present."


def build_doctor_style_summary(modality, anchor_df, predicted_probability, precision=None, coverage=None):
    risk_percent = round(float(predicted_probability) * 100, 2)

    if modality == "clinical":
        overall = (
            f"The clinical model estimates a heart-related risk of {risk_percent}%. "
            f"This rule-based explanation highlights the key medical conditions that kept the prediction stable."
        )
    else:
        overall = (
            f"The lifestyle model estimates a heart-related risk of {risk_percent}%. "
            f"This rule-based explanation highlights the key behavioral and history-related conditions that kept the prediction stable."
        )

    rule_lines = []
    for _, row in anchor_df.iterrows():
        line = build_doctor_rule_line(
            modality=modality,
            feature_name=row["feature"],
            human_name=row["human_feature_name"],
            feature_value=row["patient_value"]
        )
        if line:
            rule_lines.append(line)

    if rule_lines:
        doctor_note = (
            "The prediction remained consistent mainly because of these factors: " +
            ", ".join([x["human_feature_name"] for _, x in anchor_df.iterrows() if x["human_feature_name"]]) +
            ". This should be interpreted as a decision-support explanation, not a final medical diagnosis."
        )
    else:
        doctor_note = (
            "No strong stable rule could be extracted for this patient. "
            "This should be interpreted as a decision-support explanation, not a final medical diagnosis."
        )

    return {
        "overall_summary": overall,
        "rule_conditions": rule_lines,
        "doctor_note": doctor_note,
        "anchor_precision": None if precision is None else float(precision),
        "anchor_coverage": None if coverage is None else float(coverage)
    }


def parse_anchor_conditions(modality, anchor_names, patient_prepared_df):
    rows = []

    for condition in anchor_names:
        matched_feature = None

        for feature_name in patient_prepared_df.columns:
            if feature_name in condition:
                matched_feature = feature_name
                break

        if matched_feature is None:
            continue

        patient_value = patient_prepared_df.iloc[0][matched_feature]
        human_name = make_human_feature_name(modality, matched_feature, patient_value=patient_value)

        if modality == "lifestyle":
            if human_name is None:
                continue

            base, _ = split_one_hot_feature(matched_feature)
            if base is not None and float(patient_value) != 1.0:
                continue

        if modality == "clinical" and human_name is None:
            continue

        rows.append(
            {
                "condition": condition,
                "feature": matched_feature,
                "human_feature_name": human_name,
                "patient_value": patient_value
            }
        )

    if not rows:
        return pd.DataFrame(columns=[
            "condition",
            "feature",
            "human_feature_name",
            "patient_value"
        ])

    df = pd.DataFrame(rows).drop_duplicates(subset=["feature", "human_feature_name"]).reset_index(drop=True)
    return df


def generate_modality_anchor(
    modality,
    model,
    patient_prepared_df,
    background_df,
    predicted_probability,
    output_prefix
):
    patient_prepared_df = force_numeric_dataframe(patient_prepared_df)
    background_df = force_numeric_dataframe(background_df, columns=patient_prepared_df.columns.tolist())

    predictor = lambda x: model.predict(
        force_numeric_dataframe(pd.DataFrame(x, columns=patient_prepared_df.columns.tolist()))
    )

    explainer = AnchorTabular(
        predictor=predictor,
        feature_names=patient_prepared_df.columns.tolist()
    )

    explainer.fit(background_df.to_numpy(dtype=float), disc_perc=(25, 50, 75))

    explanation = explainer.explain(
        patient_prepared_df.iloc[0].to_numpy(dtype=float),
        threshold=0.90
    )

    anchor_names = explanation.anchor if explanation.anchor is not None else []
    precision = explanation.precision if hasattr(explanation, "precision") else None
    coverage = explanation.coverage if hasattr(explanation, "coverage") else None

    anchor_df = parse_anchor_conditions(
        modality=modality,
        anchor_names=anchor_names,
        patient_prepared_df=patient_prepared_df
    )

    txt_path = ANCHOR_DIR / f"{output_prefix}_{modality}_summary.txt"
    json_path = ANCHOR_DIR / f"{output_prefix}_{modality}_summary.json"
    csv_path = ANCHOR_DIR / f"{output_prefix}_{modality}_conditions.csv"

    anchor_df.to_csv(csv_path, index=False)

    summary = build_doctor_style_summary(
        modality=modality,
        anchor_df=anchor_df,
        predicted_probability=predicted_probability,
        precision=precision,
        coverage=coverage
    )

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"{modality.upper()} ANCHOR INTERPRETATION\n\n")
        f.write(summary["overall_summary"] + "\n\n")

        f.write("Stable rule conditions:\n")
        if summary["rule_conditions"]:
            for line in summary["rule_conditions"]:
                f.write(f"- {line}\n")
        else:
            f.write("- No strong stable rule could be extracted for this patient.\n")

        if summary["anchor_precision"] is not None:
            f.write(f"\nRule precision: {round(summary['anchor_precision'], 4)}\n")
        if summary["anchor_coverage"] is not None:
            f.write(f"Rule coverage: {round(summary['anchor_coverage'], 4)}\n")

        f.write("\nDoctor-style summary:\n")
        f.write(summary["doctor_note"] + "\n")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return {
        "conditions_csv": str(csv_path),
        "summary_txt": str(txt_path),
        "summary_json": str(json_path),
        "conditions_df": anchor_df,
        "precision": precision,
        "coverage": coverage
    }


def explain_current_patient_anchor(clinical_input, lifestyle_input, output_prefix="current_patient"):
    fusion_model = MultimodalFusionModel()

    clinical_input_df = ensure_dataframe_row(clinical_input)
    lifestyle_input_df = ensure_dataframe_row(lifestyle_input)

    prepared = fusion_model.predict_branch_scores(clinical_input_df, lifestyle_input_df)

    clinical_prepared_df = force_numeric_dataframe(prepared["clinical_input_prepared"])
    lifestyle_prepared_df = force_numeric_dataframe(prepared["lifestyle_input_prepared"])

    clinical_prob = prepared["clinical_prob"]
    lifestyle_prob = prepared["lifestyle_prob"]

    clinical_background = load_background_from_bundle(
        CLINICAL_TEST_PATH,
        fusion_model.clinical_features,
        max_samples=500
    )

    lifestyle_background = load_background_from_bundle(
        LIFESTYLE_TEST_PATH,
        fusion_model.lifestyle_features,
        max_samples=500
    )

    clinical_result = generate_modality_anchor(
        modality="clinical",
        model=fusion_model.clinical_model,
        patient_prepared_df=clinical_prepared_df,
        background_df=clinical_background,
        predicted_probability=clinical_prob,
        output_prefix=output_prefix
    )

    lifestyle_result = generate_modality_anchor(
        modality="lifestyle",
        model=fusion_model.lifestyle_model,
        patient_prepared_df=lifestyle_prepared_df,
        background_df=lifestyle_background,
        predicted_probability=lifestyle_prob,
        output_prefix=output_prefix
    )

    return {
        "clinical": clinical_result,
        "lifestyle": lifestyle_result,
        "clinical_probability": clinical_prob,
        "lifestyle_probability": lifestyle_prob
    }


def print_summary_block(summary_path):
    with open(summary_path, "r", encoding="utf-8") as f:
        print(f.read())


def main():
    clinical_sample, lifestyle_sample = build_sample_inputs()

    print("Generating patient-specific Anchor explanations...")
    result = explain_current_patient_anchor(
        clinical_input=clinical_sample,
        lifestyle_input=lifestyle_sample,
        output_prefix="current_patient"
    )

    print("\n=== ANCHOR OUTPUT FILES ===")

    print("\nClinical:")
    print("Conditions CSV :", result["clinical"]["conditions_csv"])
    print("Summary TXT    :", result["clinical"]["summary_txt"])
    print("Summary JSON   :", result["clinical"]["summary_json"])
    print("Precision      :", result["clinical"]["precision"])
    print("Coverage       :", result["clinical"]["coverage"])

    print("\nLifestyle:")
    print("Conditions CSV :", result["lifestyle"]["conditions_csv"])
    print("Summary TXT    :", result["lifestyle"]["summary_txt"])
    print("Summary JSON   :", result["lifestyle"]["summary_json"])
    print("Precision      :", result["lifestyle"]["precision"])
    print("Coverage       :", result["lifestyle"]["coverage"])

    print("\n=== CLINICAL DOCTOR-STYLE SUMMARY ===")
    print_summary_block(result["clinical"]["summary_txt"])

    print("\n=== LIFESTYLE DOCTOR-STYLE SUMMARY ===")
    print_summary_block(result["lifestyle"]["summary_txt"])


if __name__ == "__main__":
    main()