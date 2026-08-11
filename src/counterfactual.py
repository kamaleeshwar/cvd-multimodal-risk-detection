from typing import Dict, List, Tuple, Any


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except Exception:
        return default


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip().lower()


def is_yes(value: Any) -> bool:
    text = normalize_text(value)
    return text in {
        "yes", "y", "1", "true", "present", "current", "active",
        "male", "fair", "poor"
    }


def is_no(value: Any) -> bool:
    text = normalize_text(value)
    return text in {"no", "n", "0", "false", "absent", "inactive"}


def add_suggestion(
    suggestions: List[Dict[str, str]],
    factor: str,
    current_status: str,
    possible_change: str,
    reason: str,
    priority: str = "Moderate"
):
    suggestions.append(
        {
            "factor": factor,
            "current_status": current_status,
            "possible_change": possible_change,
            "reason": reason,
            "priority": priority
        }
    )


def evaluate_clinical_counterfactuals(clinical_input: Dict[str, Any]) -> List[Dict[str, str]]:
    suggestions: List[Dict[str, str]] = []

    age = safe_float(clinical_input.get("age"))
    trestbps = safe_float(clinical_input.get("trestbps"))
    dia_bp = safe_float(clinical_input.get("diaBP"))
    chol = safe_float(clinical_input.get("chol"))
    bmi = safe_float(clinical_input.get("BMI"))
    glucose = safe_float(clinical_input.get("glucose"))
    heart_rate = safe_float(clinical_input.get("heartRate"))
    oldpeak = safe_float(clinical_input.get("oldpeak"))

    smkr = int(safe_float(clinical_input.get("Smkr")))
    fbs = int(safe_float(clinical_input.get("fbs")))
    exang = int(safe_float(clinical_input.get("exang")))

    if trestbps >= 160:
        add_suggestion(
            suggestions,
            factor="Systolic Blood Pressure",
            current_status=f"{int(trestbps)} mmHg",
            possible_change="Bring systolic blood pressure closer to the normal range, ideally below 140 mmHg.",
            reason="High systolic blood pressure adds significant strain on the heart and increases cardiovascular risk.",
            priority="High"
        )
    elif trestbps >= 140:
        add_suggestion(
            suggestions,
            factor="Systolic Blood Pressure",
            current_status=f"{int(trestbps)} mmHg",
            possible_change="Improving blood pressure control may help reduce the overall risk.",
            reason="Even moderately elevated blood pressure can push the prediction toward a higher-risk category.",
            priority="Moderate"
        )

    if dia_bp >= 100:
        add_suggestion(
            suggestions,
            factor="Diastolic Blood Pressure",
            current_status=f"{int(dia_bp)} mmHg",
            possible_change="Lowering diastolic blood pressure may improve the risk profile.",
            reason="Persistently high diastolic pressure is associated with added cardiovascular stress.",
            priority="High"
        )

    if glucose >= 180:
        add_suggestion(
            suggestions,
            factor="Blood Glucose",
            current_status=f"{int(glucose)} mg/dL",
            possible_change="Better glucose control could help move the prediction toward a safer range.",
            reason="Elevated blood glucose is a major contributor to long-term heart and vessel damage.",
            priority="High"
        )
    elif glucose >= 140:
        add_suggestion(
            suggestions,
            factor="Blood Glucose",
            current_status=f"{int(glucose)} mg/dL",
            possible_change="Improving sugar control may reduce cardiovascular risk.",
            reason="Borderline or elevated glucose can still contribute to higher model risk.",
            priority="Moderate"
        )

    if chol >= 280:
        add_suggestion(
            suggestions,
            factor="Cholesterol",
            current_status=f"{int(chol)} mg/dL",
            possible_change="Lowering cholesterol may meaningfully improve the heart risk estimate.",
            reason="High cholesterol is linked to plaque buildup and narrowing of blood vessels.",
            priority="High"
        )
    elif chol >= 240:
        add_suggestion(
            suggestions,
            factor="Cholesterol",
            current_status=f"{int(chol)} mg/dL",
            possible_change="Managing cholesterol better may help improve the overall cardiovascular profile.",
            reason="Elevated cholesterol can shift the prediction toward higher risk.",
            priority="Moderate"
        )

    if bmi >= 35:
        add_suggestion(
            suggestions,
            factor="Body Weight",
            current_status=f"BMI {bmi:.1f}",
            possible_change="Gradual weight reduction could improve the predicted risk.",
            reason="Higher BMI is associated with greater strain on the cardiovascular system.",
            priority="High"
        )
    elif bmi >= 30:
        add_suggestion(
            suggestions,
            factor="Body Weight",
            current_status=f"BMI {bmi:.1f}",
            possible_change="Improving weight control may help reduce the risk level.",
            reason="Obesity-related changes can worsen blood pressure, sugar, and heart workload.",
            priority="Moderate"
        )

    if smkr == 1:
        add_suggestion(
            suggestions,
            factor="Smoking",
            current_status="Smoking history present",
            possible_change="Stopping smoking could significantly improve the heart risk profile.",
            reason="Smoking damages blood vessels and is one of the strongest modifiable risk factors.",
            priority="High"
        )

    if fbs == 1:
        add_suggestion(
            suggestions,
            factor="Fasting Blood Sugar Flag",
            current_status="Abnormal fasting blood sugar flag present",
            possible_change="Improving fasting sugar control may lower the predicted risk.",
            reason="This indicates an abnormal metabolic state that can worsen heart health.",
            priority="Moderate"
        )

    if exang == 1:
        add_suggestion(
            suggestions,
            factor="Exercise-related Chest Discomfort",
            current_status="Present",
            possible_change="Addressing exertional chest discomfort through medical evaluation may improve the clinical outlook.",
            reason="This is a clinically important symptom and strongly influences cardiovascular concern.",
            priority="High"
        )

    if oldpeak >= 2.0:
        add_suggestion(
            suggestions,
            factor="Stress-related ECG Change",
            current_status=f"{oldpeak:.2f}",
            possible_change="Improving the underlying cardiac condition associated with stress-related changes may reduce the risk.",
            reason="Marked ECG stress changes can reflect clinically important cardiac strain.",
            priority="High"
        )

    if heart_rate >= 110:
        add_suggestion(
            suggestions,
            factor="Heart Rate",
            current_status=f"{int(heart_rate)} bpm",
            possible_change="Bringing heart rate into a healthier range may help improve the prediction.",
            reason="Persistently high heart rate can indicate cardiovascular stress.",
            priority="Moderate"
        )

    return suggestions


def evaluate_lifestyle_counterfactuals(lifestyle_input: Dict[str, Any]) -> List[Dict[str, str]]:
    suggestions: List[Dict[str, str]] = []

    sleep_hours = safe_float(lifestyle_input.get("SleepHours"))
    bmi = safe_float(lifestyle_input.get("BMI"))

    physical_activities = normalize_text(lifestyle_input.get("PhysicalActivities"))
    smoker_status = normalize_text(lifestyle_input.get("SmokerStatus"))
    general_health = normalize_text(lifestyle_input.get("GeneralHealth"))
    had_diabetes = normalize_text(lifestyle_input.get("HadDiabetes"))
    alcohol_drinkers = normalize_text(lifestyle_input.get("AlcoholDrinkers"))
    had_angina = normalize_text(lifestyle_input.get("HadAngina"))
    had_stroke = normalize_text(lifestyle_input.get("HadStroke"))
    had_kidney_disease = normalize_text(lifestyle_input.get("HadKidneyDisease"))

    if sleep_hours > 0 and sleep_hours < 6:
        add_suggestion(
            suggestions,
            factor="Sleep Duration",
            current_status=f"{sleep_hours:.1f} hours",
            possible_change="Improving sleep duration toward a healthier range may support better heart health.",
            reason="Poor sleep is associated with higher cardiovascular and metabolic stress.",
            priority="Moderate"
        )

    if physical_activities in {"no", "none", "inactive"}:
        add_suggestion(
            suggestions,
            factor="Physical Activity",
            current_status="Low or absent",
            possible_change="Increasing regular physical activity may help reduce the predicted risk.",
            reason="Physical inactivity is a modifiable lifestyle factor strongly linked to heart risk.",
            priority="High"
        )

    if "current smoker" in smoker_status or "every day" in smoker_status or "some days" in smoker_status:
        add_suggestion(
            suggestions,
            factor="Smoking Habit",
            current_status=lifestyle_input.get("SmokerStatus", "Current smoker"),
            possible_change="Stopping smoking could significantly improve the predicted outcome.",
            reason="Active smoking remains one of the strongest modifiable contributors to cardiovascular disease.",
            priority="High"
        )

    if had_diabetes == "yes":
        add_suggestion(
            suggestions,
            factor="Diabetes History",
            current_status="Present",
            possible_change="Stronger diabetes control may help move the risk toward a safer range.",
            reason="Diabetes substantially increases long-term cardiovascular burden.",
            priority="High"
        )

    if general_health in {"fair", "poor"}:
        add_suggestion(
            suggestions,
            factor="General Health Status",
            current_status=lifestyle_input.get("GeneralHealth", "Fair/Poor"),
            possible_change="Improving overall health status through sustained lifestyle and medical management may reduce risk.",
            reason="Poorer self-reported health often reflects multiple overlapping risk factors.",
            priority="Moderate"
        )

    if alcohol_drinkers == "yes":
        add_suggestion(
            suggestions,
            factor="Alcohol Intake",
            current_status="Alcohol use present",
            possible_change="Reducing alcohol intake may support a healthier cardiovascular profile.",
            reason="Alcohol can worsen blood pressure, sleep, and overall heart health in some patients.",
            priority="Moderate"
        )

    if had_angina == "yes":
        add_suggestion(
            suggestions,
            factor="History of Angina",
            current_status="Present",
            possible_change="Regular cardiac follow-up and symptom management are important to reduce future risk.",
            reason="Prior angina is a clinically important warning sign for heart-related risk.",
            priority="High"
        )

    if had_stroke == "yes":
        add_suggestion(
            suggestions,
            factor="History of Stroke",
            current_status="Present",
            possible_change="Strict control of vascular risk factors is important for lowering future cardiovascular risk.",
            reason="Previous stroke suggests underlying vascular disease and raises long-term cardiovascular concern.",
            priority="High"
        )

    if had_kidney_disease == "yes":
        add_suggestion(
            suggestions,
            factor="Kidney Disease History",
            current_status="Present",
            possible_change="Close monitoring and management of kidney-related health may help improve the overall risk profile.",
            reason="Kidney disease is closely associated with cardiovascular complications.",
            priority="High"
        )

    if bmi >= 30:
        add_suggestion(
            suggestions,
            factor="Lifestyle-related Weight Status",
            current_status=f"BMI {bmi:.1f}",
            possible_change="Weight reduction may improve the predicted cardiovascular risk.",
            reason="Excess body weight contributes to blood pressure, sugar, and heart strain.",
            priority="Moderate"
        )

    return suggestions


def rank_suggestions(suggestions: List[Dict[str, str]]) -> List[Dict[str, str]]:
    priority_order = {"High": 0, "Moderate": 1, "Low": 2}
    return sorted(
        suggestions,
        key=lambda x: (priority_order.get(x["priority"], 3), x["factor"])
    )


def build_counterfactual_text(
    final_risk_level: str,
    suggestions: List[Dict[str, str]]
) -> str:
    if not suggestions:
        if final_risk_level == "Low":
            return (
                "The current profile does not show strong modifiable factors pushing the prediction upward. "
                "Maintaining healthy habits may help keep the risk in the lower range."
            )
        return (
            "The prediction is influenced by factors that may not all be easily modifiable. "
            "Continued clinical monitoring and healthy lifestyle management are recommended."
        )

    if final_risk_level == "High":
        intro = (
            "The patient is currently in the high-risk range. "
            "The prediction may move toward a safer range if the following modifiable factors are improved:"
        )
    elif final_risk_level == "Moderate":
        intro = (
            "The patient is currently in the moderate-risk range. "
            "The risk may reduce further if the following factors are improved:"
        )
    else:
        intro = (
            "The patient is currently in the low-risk range. "
            "Maintaining or improving the following modifiable factors may help keep the risk controlled:"
        )

    top_actions = suggestions[:4]
    action_lines = [f"- {item['possible_change']}" for item in top_actions]

    return intro + "\n" + "\n".join(action_lines)


def generate_counterfactual_explanation(
    clinical_input: Dict[str, Any],
    lifestyle_input: Dict[str, Any],
    final_risk_level: str
) -> Dict[str, Any]:
    clinical_suggestions = evaluate_clinical_counterfactuals(clinical_input)
    lifestyle_suggestions = evaluate_lifestyle_counterfactuals(lifestyle_input)

    all_suggestions = clinical_suggestions + lifestyle_suggestions
    all_suggestions = rank_suggestions(all_suggestions)

    summary_text = build_counterfactual_text(final_risk_level, all_suggestions)

    return {
        "final_risk_level": final_risk_level,
        "modifiable_factor_count": len(all_suggestions),
        "top_priority_actions": all_suggestions[:5],
        "counterfactual_summary": summary_text
    }


def print_counterfactual_result(result: Dict[str, Any]):
    print("\n=== COUNTERFACTUAL EXPLANATION OUTPUT ===")
    print("final_risk_level:", result["final_risk_level"])
    print("modifiable_factor_count:", result["modifiable_factor_count"])
    print("counterfactual_summary:", result["counterfactual_summary"])

    print("\nTop Priority Actions:")
    if result["top_priority_actions"]:
        for idx, item in enumerate(result["top_priority_actions"], start=1):
            print(f"{idx}. [{item['priority']}] {item['factor']}")
            print(f"   Current Status : {item['current_status']}")
            print(f"   Possible Change: {item['possible_change']}")
            print(f"   Reason         : {item['reason']}")
    else:
        print("No strong modifiable factors identified.")


def build_sample_inputs() -> Tuple[Dict[str, Any], Dict[str, Any], str]:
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

    final_risk_level = "High"
    return clinical_sample, lifestyle_sample, final_risk_level


def main():
    clinical_input, lifestyle_input, final_risk_level = build_sample_inputs()

    result = generate_counterfactual_explanation(
        clinical_input=clinical_input,
        lifestyle_input=lifestyle_input,
        final_risk_level=final_risk_level
    )

    print_counterfactual_result(result)


if __name__ == "__main__":
    main()