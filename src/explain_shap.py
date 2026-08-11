from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

from multimodal_fusion import MultimodalFusionModel, build_sample_inputs


warnings.filterwarnings("ignore")


MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")
SHAP_DIR = RESULTS_DIR / "shap"
SHAP_DIR.mkdir(parents=True, exist_ok=True)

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


def load_background_from_bundle(bundle_path, feature_names, max_samples=50):
    if bundle_path.exists():
        bundle = joblib.load(bundle_path)
        if isinstance(bundle, dict) and "X_test" in bundle:
            X_test = bundle["X_test"]
            if isinstance(X_test, pd.DataFrame) and not X_test.empty:
                X_test = X_test.copy()
                X_test = force_numeric_dataframe(X_test, columns=feature_names)
                if len(X_test) > max_samples:
                    X_test = X_test.sample(n=max_samples, random_state=42)
                return X_test.reset_index(drop=True)

    return pd.DataFrame(
        np.zeros((1, len(feature_names)), dtype=float),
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


def build_reason_line(modality, feature_name, human_name, feature_value, shap_value):
    direction = "increasing" if shap_value > 0 else "reducing"
    readable_value = patient_value_to_text(feature_value)

    if human_name is None:
        return None

    if modality == "clinical":
        templates = {
            "age": f"Your age ({readable_value}) is {direction} the overall heart risk in this assessment.",
            "Smkr": f"Your smoking history is {direction} the overall heart risk.",
            "oldpeak": f"The stress-related ECG change value ({readable_value}) is {direction} the heart risk.",
            "fbs": f"Your fasting blood sugar status is {direction} the overall risk.",
            "cp": f"The chest pain pattern entered here is {direction} the final risk.",
            "restecg": f"The resting ECG result is {direction} the overall risk pattern.",
            "exang": f"Exercise-related chest discomfort is {direction} the heart risk.",
            "chol": f"Your cholesterol level ({readable_value}) is {direction} the overall cardiovascular risk.",
            "trestbps": f"Your systolic blood pressure ({readable_value}) is {direction} the overall risk.",
            "diaBP": f"Your diastolic blood pressure ({readable_value}) is {direction} the overall risk.",
            "BMI": f"Your body weight status with BMI {readable_value} is {direction} the risk.",
            "heartRate": f"Your heart rate ({readable_value}) is {direction} the current risk level.",
            "glucose": f"Your blood glucose level ({readable_value}) is {direction} the current risk.",
            "sex": f"Your sex-related pattern in the model is {direction} the overall heart risk."
        }
        return templates.get(
            feature_name,
            f"Your {human_name} value ({readable_value}) is {direction} the overall heart risk."
        )

    if ":" in human_name:
        return f"Your {human_name} is {direction} the overall lifestyle-related heart risk."

    if feature_name == "SleepHours":
        return f"Your sleep duration ({readable_value} hours) is {direction} the overall lifestyle-related heart risk."

    if feature_name == "BMI":
        return f"Your body weight status with BMI {readable_value} is {direction} the overall lifestyle-related heart risk."

    return f"Your {human_name} is {direction} the overall lifestyle-related heart risk."


def build_doctor_style_summary(modality, shap_importance_df, predicted_probability):
    top_positive = shap_importance_df[shap_importance_df["shap_value"] > 0] \
        .sort_values("abs_shap_value", ascending=False) \
        .head(4)

    top_negative = shap_importance_df[shap_importance_df["shap_value"] < 0] \
        .sort_values("abs_shap_value", ascending=False) \
        .head(2)

    increasing_lines = []
    reducing_lines = []

    for _, row in top_positive.iterrows():
        line = build_reason_line(
            modality=modality,
            feature_name=row["feature"],
            human_name=row["human_feature_name"],
            feature_value=row["patient_value"],
            shap_value=row["shap_value"]
        )
        if line:
            increasing_lines.append(line)

    for _, row in top_negative.iterrows():
        line = build_reason_line(
            modality=modality,
            feature_name=row["feature"],
            human_name=row["human_feature_name"],
            feature_value=row["patient_value"],
            shap_value=row["shap_value"]
        )
        if line:
            reducing_lines.append(line)

    risk_percent = round(float(predicted_probability) * 100, 2)

    if modality == "clinical":
        overall = (
            f"The clinical model estimates a heart-related risk of {risk_percent}%. "
            f"This explanation focuses on the medical factors from this patient's current input."
        )
    else:
        overall = (
            f"The lifestyle model estimates a heart-related risk of {risk_percent}%. "
            f"This explanation focuses on the behavioral and health-history factors from this patient's current input."
        )

    positive_names = [
        x for x in top_positive["human_feature_name"].tolist()
        if x is not None
    ]

    if positive_names:
        summary_sentence = "The main factors driving this result are " + ", ".join(positive_names) + "."
    else:
        summary_sentence = "No strong risk-increasing factors stood out prominently for this patient."

    return {
        "overall_summary": overall,
        "what_is_increasing_risk": increasing_lines,
        "what_may_be_helping_or_less_concerning": reducing_lines,
        "doctor_note": summary_sentence + " This should be interpreted as a decision-support explanation, not a final medical diagnosis."
    }


def save_clean_waterfall_plot(explanation, output_path, max_display=8):
    plt.figure(figsize=(10, 6))
    shap.plots.waterfall(explanation, max_display=max_display, show=False)
    plt.tight_layout()
    plt.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close()


def save_clean_bar_plot(explanation, output_path, max_display=8):
    plt.figure(figsize=(10, 6))
    shap.plots.bar(explanation, max_display=max_display, show=False)
    plt.tight_layout()
    plt.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close()


def compute_patient_shap(model, X_background, X_patient):
    X_background = force_numeric_dataframe(X_background, columns=X_patient.columns.tolist())
    X_patient = force_numeric_dataframe(X_patient, columns=X_patient.columns.tolist())

    def predict_fn(x):
        x_df = pd.DataFrame(x, columns=X_patient.columns)
        x_df = force_numeric_dataframe(x_df, columns=X_patient.columns.tolist())
        return model.predict_proba(x_df)[:, 1]

    background_array = X_background.to_numpy(dtype=float)
    patient_array = X_patient.to_numpy(dtype=float)

    explainer = shap.KernelExplainer(predict_fn, background_array)
    shap_values = explainer.shap_values(patient_array, nsamples=100)

    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    expected_value = explainer.expected_value
    if isinstance(expected_value, (list, np.ndarray)):
        expected_value = float(np.array(expected_value).reshape(-1)[0])

    return shap.Explanation(
        values=np.array(shap_values[0], dtype=float),
        base_values=float(expected_value),
        data=patient_array[0],
        feature_names=X_patient.columns.tolist()
    )


def explanation_to_dataframe(explanation, patient_row_df, modality):
    rows = []

    for idx, feature_name in enumerate(explanation.feature_names):
        patient_value = patient_row_df.iloc[0, idx]
        shap_value = float(explanation.values[idx])
        human_name = make_human_feature_name(modality, feature_name, patient_value=patient_value)

        if modality == "lifestyle":
            if human_name is None:
                continue

            base, _ = split_one_hot_feature(feature_name)
            if base is not None and float(patient_value) != 1.0:
                continue

        rows.append(
            {
                "feature": feature_name,
                "human_feature_name": human_name,
                "patient_value": patient_value,
                "shap_value": shap_value,
                "abs_shap_value": abs(shap_value)
            }
        )

    if not rows:
        return pd.DataFrame(columns=[
            "feature",
            "human_feature_name",
            "patient_value",
            "shap_value",
            "abs_shap_value"
        ])

    df = pd.DataFrame(rows)
    df = df.sort_values("abs_shap_value", ascending=False).reset_index(drop=True)
    return df


def generate_modality_shap(
    modality,
    model,
    patient_prepared_df,
    background_df,
    predicted_probability,
    output_prefix
):
    patient_prepared_df = force_numeric_dataframe(patient_prepared_df)
    background_df = force_numeric_dataframe(background_df, columns=patient_prepared_df.columns.tolist())

    explanation = compute_patient_shap(
        model=model,
        X_background=background_df,
        X_patient=patient_prepared_df
    )

    importance_df = explanation_to_dataframe(explanation, patient_prepared_df, modality=modality)

    waterfall_path = SHAP_DIR / f"{output_prefix}_{modality}_waterfall.png"
    bar_path = SHAP_DIR / f"{output_prefix}_{modality}_bar.png"
    csv_path = SHAP_DIR / f"{output_prefix}_{modality}_top_features.csv"
    txt_path = SHAP_DIR / f"{output_prefix}_{modality}_summary.txt"
    json_path = SHAP_DIR / f"{output_prefix}_{modality}_summary.json"

    save_clean_waterfall_plot(explanation, waterfall_path, max_display=8)
    save_clean_bar_plot(explanation, bar_path, max_display=8)

    top_df = importance_df.head(10).copy()
    top_df.to_csv(csv_path, index=False)

    summary = build_doctor_style_summary(
        modality=modality,
        shap_importance_df=top_df,
        predicted_probability=predicted_probability
    )

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"{modality.upper()} SHAP INTERPRETATION\n\n")
        f.write(summary["overall_summary"] + "\n\n")

        f.write("What is increasing the risk:\n")
        if summary["what_is_increasing_risk"]:
            for line in summary["what_is_increasing_risk"]:
                f.write(f"- {line}\n")
        else:
            f.write("- No major risk-increasing factor stood out strongly.\n")

        f.write("\nWhat may be helping or less concerning:\n")
        if summary["what_may_be_helping_or_less_concerning"]:
            for line in summary["what_may_be_helping_or_less_concerning"]:
                f.write(f"- {line}\n")
        else:
            f.write("- No clear protective factor stood out strongly in this explanation.\n")

        f.write("\nDoctor-style summary:\n")
        f.write(summary["doctor_note"] + "\n")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return {
        "waterfall_plot": str(waterfall_path),
        "bar_plot": str(bar_path),
        "top_features_csv": str(csv_path),
        "summary_txt": str(txt_path),
        "summary_json": str(json_path),
        "top_features": top_df
    }


def explain_current_patient_shap(clinical_input, lifestyle_input, output_prefix="current_patient"):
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
        max_samples=40
    )

    lifestyle_background = load_background_from_bundle(
        LIFESTYLE_TEST_PATH,
        fusion_model.lifestyle_features,
        max_samples=25
    )

    clinical_result = generate_modality_shap(
        modality="clinical",
        model=fusion_model.clinical_model,
        patient_prepared_df=clinical_prepared_df,
        background_df=clinical_background,
        predicted_probability=clinical_prob,
        output_prefix=output_prefix
    )

    lifestyle_result = generate_modality_shap(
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

    print("Generating patient-specific SHAP explanations...")
    result = explain_current_patient_shap(
        clinical_input=clinical_sample,
        lifestyle_input=lifestyle_sample,
        output_prefix="current_patient"
    )

    print("\n=== SHAP OUTPUT FILES ===")

    print("\nClinical:")
    print("Waterfall Plot :", result["clinical"]["waterfall_plot"])
    print("Bar Plot       :", result["clinical"]["bar_plot"])
    print("Top Features   :", result["clinical"]["top_features_csv"])
    print("Summary TXT    :", result["clinical"]["summary_txt"])
    print("Summary JSON   :", result["clinical"]["summary_json"])

    print("\nLifestyle:")
    print("Waterfall Plot :", result["lifestyle"]["waterfall_plot"])
    print("Bar Plot       :", result["lifestyle"]["bar_plot"])
    print("Top Features   :", result["lifestyle"]["top_features_csv"])
    print("Summary TXT    :", result["lifestyle"]["summary_txt"])
    print("Summary JSON   :", result["lifestyle"]["summary_json"])

    print("\n=== CLINICAL DOCTOR-STYLE SUMMARY ===")
    print_summary_block(result["clinical"]["summary_txt"])

    print("\n=== LIFESTYLE DOCTOR-STYLE SUMMARY ===")
    print_summary_block(result["lifestyle"]["summary_txt"])


if __name__ == "__main__":
    main()