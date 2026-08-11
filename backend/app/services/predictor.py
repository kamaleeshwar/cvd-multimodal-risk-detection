from typing import Any, Dict, List


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except Exception:
        return default


def safe_int(value: Any, default: int = 0) -> int:
    try:
        if value is None or value == "":
            return default
        return int(float(value))
    except Exception:
        return default


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip().lower()


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(value, high))


def to_percent(value: float) -> float:
    return round(clamp(float(value), 0.0, 1.0) * 100.0, 2)


def level_rank(level: str) -> int:
    value = str(level or "").strip().lower()
    if value == "high":
        return 3
    if value == "moderate":
        return 2
    return 1


def label_bonus(label: str) -> float:
    bonus_map = {
        "Glucose": 0.34,
        "Has Diabetes": 0.32,
        "Systolic BP": 0.28,
        "Diastolic BP": 0.28,
        "Fasting Blood Sugar": 0.22,
        "ECG Stress Depression": 0.20,
        "Chest Pain During Exercise": 0.20,
        "Has Angina": 0.18,
        "Heart Rate": 0.12,
        "Cholesterol": 0.10,
        "Has Stroke": 0.10,
        "Has Kidney Disease": 0.10,
        "BMI": 0.06,
        "Smoker Status": 0.05,
        "Physical Activity": 0.02,
        "Sleep Hours": 0.01,
        "Alcohol Consumption": 0.01
    }
    return bonus_map.get(label, 0.01)


def join_labels(labels: List[str]) -> str:
    if not labels:
        return ""
    if len(labels) == 1:
        return labels[0]
    if len(labels) == 2:
        return f"{labels[0]} and {labels[1]}"
    return ", ".join(labels[:-1]) + f", and {labels[-1]}"


def get_sbp_level(value: float) -> str:
    if value < 120:
        return "Low"
    if value < 140:
        return "Moderate"
    return "High"


def get_dbp_level(value: float) -> str:
    if value < 80:
        return "Low"
    if value < 90:
        return "Moderate"
    return "High"


def get_chol_level(value: float) -> str:
    if value < 200:
        return "Low"
    if value < 240:
        return "Moderate"
    return "High"


def get_bmi_level(value: float) -> str:
    if value < 25:
        return "Low"
    if value < 30:
        return "Moderate"
    return "High"


def get_heart_rate_level(value: float) -> str:
    if value < 100:
        return "Low"
    if value <= 120:
        return "Moderate"
    return "High"


def get_glucose_level(value: float) -> str:
    if value < 110:
        return "Low"
    if value < 180:
        return "Moderate"
    return "High"


def get_oldpeak_level(value: float) -> str:
    if value < 1:
        return "Low"
    if value < 2:
        return "Moderate"
    return "High"


def get_binary_level(value: int) -> str:
    return "High" if int(value) == 1 else "Low"


def get_sleep_level(value: float) -> str:
    if value < 4:
        return "Moderate"
    if value <= 9:
        return "Low"
    return "Low"


def get_physical_activity_level(value: Any) -> str:
    return "Low" if normalize_text(value) == "yes" else "Low"


def get_smoker_level(value: Any) -> str:
    text = normalize_text(value)
    if "never" in text:
        return "Low"
    if "former" in text:
        return "Low"
    if "current" in text:
        return "Moderate"
    return "Low"


def get_alcohol_level(value: Any) -> str:
    return "Low"


def get_has_condition_level(value: Any) -> str:
    return "High" if normalize_text(value) == "yes" else "Low"


def get_clinical_sbp(clinical_input: Dict[str, Any]) -> float:
    return safe_float(clinical_input.get("systolic_bp", clinical_input.get("trestbps", 0)))


def get_clinical_dbp(clinical_input: Dict[str, Any]) -> float:
    return safe_float(clinical_input.get("diastolic_bp", clinical_input.get("diaBP", 0)))


def get_lifestyle_physical(lifestyle_input: Dict[str, Any]) -> Any:
    return lifestyle_input.get("physical_activity", lifestyle_input.get("PhysicalActivities", "No"))


def get_lifestyle_sleep(lifestyle_input: Dict[str, Any]) -> float:
    return safe_float(lifestyle_input.get("sleep_hours", lifestyle_input.get("SleepHours", 0)))


def get_lifestyle_smoker(lifestyle_input: Dict[str, Any]) -> Any:
    return lifestyle_input.get("smoker_status", lifestyle_input.get("SmokerStatus", ""))


def get_lifestyle_alcohol(lifestyle_input: Dict[str, Any]) -> Any:
    return lifestyle_input.get("alcohol_use", lifestyle_input.get("AlcoholDrinkers", "No"))


def get_lifestyle_diabetes(lifestyle_input: Dict[str, Any]) -> Any:
    return lifestyle_input.get("has_diabetes", lifestyle_input.get("HadDiabetes", "No"))


def get_lifestyle_stroke(lifestyle_input: Dict[str, Any]) -> Any:
    return lifestyle_input.get("has_stroke", lifestyle_input.get("HadStroke", "No"))


def get_lifestyle_angina(lifestyle_input: Dict[str, Any]) -> Any:
    return lifestyle_input.get("has_angina", lifestyle_input.get("HadAngina", "No"))


def get_lifestyle_kidney(lifestyle_input: Dict[str, Any]) -> Any:
    return lifestyle_input.get("has_kidney_disease", lifestyle_input.get("HadKidneyDisease", "No"))


def build_factor_insights(clinical_input: Dict[str, Any], lifestyle_input: Dict[str, Any]) -> List[Dict[str, str]]:
    sbp = get_clinical_sbp(clinical_input)
    dbp = get_clinical_dbp(clinical_input)
    chol = safe_float(clinical_input.get("chol", 0))
    bmi = safe_float(clinical_input.get("BMI", 0))
    heart_rate = safe_float(clinical_input.get("heartRate", 0))
    glucose = safe_float(clinical_input.get("glucose", 0))
    oldpeak = safe_float(clinical_input.get("oldpeak", 0))
    fbs = safe_int(clinical_input.get("fbs", 0))
    exang = safe_int(clinical_input.get("exang", 0))

    sleep_hours = get_lifestyle_sleep(lifestyle_input)
    physical = get_lifestyle_physical(lifestyle_input)
    smoker = get_lifestyle_smoker(lifestyle_input)
    alcohol = get_lifestyle_alcohol(lifestyle_input)
    diabetes = get_lifestyle_diabetes(lifestyle_input)
    stroke = get_lifestyle_stroke(lifestyle_input)
    angina = get_lifestyle_angina(lifestyle_input)
    kidney = get_lifestyle_kidney(lifestyle_input)

    glucose_level = get_glucose_level(glucose)
    oldpeak_level = get_oldpeak_level(oldpeak)
    fbs_level = get_binary_level(fbs)
    exang_level = get_binary_level(exang)
    diabetes_level = get_has_condition_level(diabetes)
    stroke_level = get_has_condition_level(stroke)
    angina_level = get_has_condition_level(angina)
    kidney_level = get_has_condition_level(kidney)

    return [
        {
            "label": "Systolic BP",
            "value": f"{int(sbp)} mmHg",
            "level": get_sbp_level(sbp),
            "meaning": "Systolic blood pressure is an important cardiovascular severity indicator."
        },
        {
            "label": "Diastolic BP",
            "value": f"{int(dbp)} mmHg",
            "level": get_dbp_level(dbp),
            "meaning": "Diastolic pressure reflects cardiovascular burden and vascular strain."
        },
        {
            "label": "Cholesterol",
            "value": f"{int(chol)} mg/dL",
            "level": get_chol_level(chol),
            "meaning": (
                "Cholesterol contributes to lipid-related cardiovascular risk."
                if get_chol_level(chol) in ["Moderate", "High"]
                else "Cholesterol is currently not a dominant contributor in this case."
            )
        },
        {
            "label": "BMI",
            "value": f"{bmi:.1f}",
            "level": get_bmi_level(bmi),
            "meaning": "BMI is a background metabolic factor."
        },
        {
            "label": "Heart Rate",
            "value": f"{int(heart_rate)} bpm",
            "level": get_heart_rate_level(heart_rate),
            "meaning": "Heart rate reflects current cardiovascular response and physiological stress."
        },
        {
            "label": "Glucose",
            "value": f"{int(glucose)} mg/dL",
            "level": glucose_level,
            "meaning": (
                "Glucose contributes to metabolic-cardiovascular burden."
                if glucose_level in ["Moderate", "High"]
                else "Glucose is currently within a safer range and is not a dominant contributor in this case."
            )
        },
        {
            "label": "ECG Stress Depression",
            "value": f"{oldpeak:.1f}",
            "level": oldpeak_level,
            "meaning": (
                "ECG stress depression reflects exercise-induced cardiac stress."
                if oldpeak_level in ["Moderate", "High"]
                else "No significant stress-related ECG abnormality is contributing in this case."
            )
        },
        {
            "label": "Fasting Blood Sugar",
            "value": "High" if fbs == 1 else "Normal",
            "level": fbs_level,
            "meaning": (
                "Abnormal fasting blood sugar adds metabolic risk."
                if fbs_level == "High"
                else "Fasting blood sugar is currently not adding major metabolic burden."
            )
        },
        {
            "label": "Chest Pain During Exercise",
            "value": "Yes" if exang == 1 else "No",
            "level": exang_level,
            "meaning": (
                "Chest pain during exercise is a clinically relevant cardiac warning sign."
                if exang_level == "High"
                else "Chest pain during exercise is not contributing to the current risk profile."
            )
        },
        {
            "label": "Physical Activity",
            "value": str(physical),
            "level": get_physical_activity_level(physical),
            "meaning": "Physical activity is treated as a lower-priority lifestyle context factor."
        },
        {
            "label": "Sleep Hours",
            "value": f"{sleep_hours:.0f} hours",
            "level": get_sleep_level(sleep_hours),
            "meaning": "Sleep duration provides background recovery context."
        },
        {
            "label": "Smoker Status",
            "value": str(smoker),
            "level": get_smoker_level(smoker),
            "meaning": "Smoking contributes to vascular and long-term cardiovascular risk."
        },
        {
            "label": "Alcohol Consumption",
            "value": str(alcohol),
            "level": get_alcohol_level(alcohol),
            "meaning": "Alcohol use is treated as a lower-priority lifestyle context factor."
        },
        {
            "label": "Has Diabetes",
            "value": str(diabetes),
            "level": diabetes_level,
            "meaning": (
                "Diabetes increases chronic cardiovascular burden when present."
                if diabetes_level == "High"
                else "Diabetes is not contributing to the current risk profile."
            )
        },
        {
            "label": "Has Stroke",
            "value": str(stroke),
            "level": stroke_level,
            "meaning": (
                "Stroke history increases overall vascular burden when present."
                if stroke_level == "High"
                else "Stroke history is not adding major burden in this case."
            )
        },
        {
            "label": "Has Angina",
            "value": str(angina),
            "level": angina_level,
            "meaning": (
                "Angina indicates current cardiac burden when present."
                if angina_level == "High"
                else "Angina is not contributing to the current risk profile."
            )
        },
        {
            "label": "Has Kidney Disease",
            "value": str(kidney),
            "level": kidney_level,
            "meaning": (
                "Kidney disease increases systemic cardiovascular burden when present."
                if kidney_level == "High"
                else "Kidney disease is not adding major burden in this case."
            )
        }
    ]


def apply_clinical_context_adjustment(ranked_items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    has_high_clinical = any(
        item["label"] in [
            "Glucose",
            "Has Diabetes",
            "Systolic BP",
            "Diastolic BP",
            "Fasting Blood Sugar",
            "ECG Stress Depression",
            "Chest Pain During Exercise",
            "Has Angina",
            "Cholesterol"
        ] and item["level"] == "High"
        for item in ranked_items
    )

    has_moderate_or_high_clinical = any(
        item["label"] in [
            "Glucose",
            "Has Diabetes",
            "Systolic BP",
            "Diastolic BP",
            "Fasting Blood Sugar",
            "ECG Stress Depression",
            "Chest Pain During Exercise",
            "Has Angina",
            "Heart Rate",
            "Cholesterol"
        ] and item["level"] in ["Moderate", "High"]
        for item in ranked_items
    )

    adjusted = []

    for item in ranked_items:
        updated = dict(item)
        label = updated["label"]
        score = float(updated.get("rank_score", 0.0))

        if label in ["Physical Activity", "Sleep Hours", "Alcohol Consumption"]:
            if has_high_clinical:
                score -= 0.35
            elif has_moderate_or_high_clinical:
                score -= 0.20

        if label == "Smoker Status" and has_high_clinical:
            score -= 0.10

        if label == "Heart Rate" and has_high_clinical and updated["level"] == "Moderate":
            score -= 0.05

        updated["rank_score"] = round(max(score, 0.01), 2)
        adjusted.append(updated)

    adjusted.sort(
        key=lambda x: (level_rank(x.get("level")), x.get("rank_score", 0.0)),
        reverse=True
    )
    return adjusted


def rank_factor_insights(factor_insights: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    ranked: List[Dict[str, Any]] = []

    for item in factor_insights:
        level = item.get("level", "Low")
        label = item.get("label", "")

        if level == "High":
            base = 3.0
        elif level == "Moderate":
            base = 2.0
        else:
            base = 1.0

        score = round(base + label_bonus(label), 2)

        updated = dict(item)
        updated["rank_score"] = score
        ranked.append(updated)

    ranked.sort(
        key=lambda x: (level_rank(x.get("level")), x.get("rank_score", 0.0)),
        reverse=True
    )

    return apply_clinical_context_adjustment(ranked)


def compute_branch_scores(clinical_input: Dict[str, Any], lifestyle_input: Dict[str, Any]) -> Dict[str, float]:
    clinical_score = 0.08
    lifestyle_score = 0.05
    critical_boost = 0.0

    sbp = get_clinical_sbp(clinical_input)
    dbp = get_clinical_dbp(clinical_input)
    chol = safe_float(clinical_input.get("chol", 0))
    bmi = safe_float(clinical_input.get("BMI", 0))
    heart_rate = safe_float(clinical_input.get("heartRate", 0))
    glucose = safe_float(clinical_input.get("glucose", 0))
    oldpeak = safe_float(clinical_input.get("oldpeak", 0))
    fbs = safe_int(clinical_input.get("fbs", 0))
    exang = safe_int(clinical_input.get("exang", 0))

    if get_sbp_level(sbp) == "Moderate":
        clinical_score += 0.18
    elif get_sbp_level(sbp) == "High":
        clinical_score += 0.28

    if get_dbp_level(dbp) == "Moderate":
        clinical_score += 0.16
    elif get_dbp_level(dbp) == "High":
        clinical_score += 0.24

    if get_chol_level(chol) == "Moderate":
        clinical_score += 0.05
    elif get_chol_level(chol) == "High":
        clinical_score += 0.10

    if get_bmi_level(bmi) == "Moderate":
        clinical_score += 0.02
    elif get_bmi_level(bmi) == "High":
        clinical_score += 0.05

    if get_heart_rate_level(heart_rate) == "Moderate":
        clinical_score += 0.02
    elif get_heart_rate_level(heart_rate) == "High":
        clinical_score += 0.05

    if get_glucose_level(glucose) == "Moderate":
        clinical_score += 0.08
    elif get_glucose_level(glucose) == "High":
        clinical_score += 0.16

    if get_oldpeak_level(oldpeak) == "Moderate":
        clinical_score += 0.06
    elif get_oldpeak_level(oldpeak) == "High":
        clinical_score += 0.14

    if fbs == 1:
        clinical_score += 0.08

    if exang == 1:
        clinical_score += 0.10

    smoker = get_lifestyle_smoker(lifestyle_input)
    diabetes = get_lifestyle_diabetes(lifestyle_input)
    stroke = get_lifestyle_stroke(lifestyle_input)
    angina = get_lifestyle_angina(lifestyle_input)
    kidney = get_lifestyle_kidney(lifestyle_input)

    smoker_level = get_smoker_level(smoker)
    if smoker_level == "Moderate":
        lifestyle_score += 0.06

    if get_has_condition_level(diabetes) == "High":
        lifestyle_score += 0.12
    if get_has_condition_level(stroke) == "High":
        lifestyle_score += 0.10
    if get_has_condition_level(angina) == "High":
        lifestyle_score += 0.14
    if get_has_condition_level(kidney) == "High":
        lifestyle_score += 0.10

    fusion_score = (clinical_score * 0.78) + (lifestyle_score * 0.22)

    if sbp >= 180:
        critical_boost += 0.22
    elif sbp >= 140:
        critical_boost += 0.10
    elif sbp >= 120:
        critical_boost += 0.04

    if dbp >= 120:
        critical_boost += 0.20
    elif dbp >= 90:
        critical_boost += 0.10
    elif dbp >= 80:
        critical_boost += 0.04

    if chol >= 240:
        critical_boost += 0.08
    elif chol >= 200:
        critical_boost += 0.04

    if glucose >= 180:
        critical_boost += 0.12
    elif glucose >= 110:
        critical_boost += 0.05

    if oldpeak >= 2:
        critical_boost += 0.10
    elif oldpeak >= 1:
        critical_boost += 0.04

    if normalize_text(angina) == "yes":
        critical_boost += 0.12

    if exang == 1:
        critical_boost += 0.08

    raw_final_score = fusion_score + critical_boost
    final_score = min(raw_final_score, 0.99)

    has_major_moderate = (
        get_sbp_level(sbp) == "Moderate"
        or get_dbp_level(dbp) == "Moderate"
        or get_chol_level(chol) == "Moderate"
        or get_glucose_level(glucose) == "Moderate"
        or get_oldpeak_level(oldpeak) == "Moderate"
        or normalize_text(angina) == "yes"
        or exang == 1
        or get_smoker_level(smoker) == "Moderate"
        or get_has_condition_level(diabetes) == "High"
        or get_has_condition_level(stroke) == "High"
        or get_has_condition_level(kidney) == "High"
        or fbs == 1
    )

    has_major_high = (
        get_sbp_level(sbp) == "High"
        or get_dbp_level(dbp) == "High"
        or get_chol_level(chol) == "High"
        or get_glucose_level(glucose) == "High"
        or get_oldpeak_level(oldpeak) == "High"
        or normalize_text(angina) == "yes"
        or (exang == 1 and get_sbp_level(sbp) != "Low")
        or fbs == 1
    )

    if has_major_moderate:
        final_score = max(final_score, 0.40)

    if has_major_high:
        final_score = max(final_score, 0.70)

    return {
        "clinical_score": min(clinical_score, 0.99),
        "lifestyle_score": min(lifestyle_score, 0.99),
        "fusion_score": min(fusion_score, 0.99),
        "critical_boost": critical_boost,
        "final_score": min(final_score, 0.99)
    }


def base_risk_from_score(final_score: float) -> str:
    percent = to_percent(final_score)
    if percent < 40:
        return "Low"
    if percent < 70:
        return "Moderate"
    return "High"


def get_primary_contributors(factor_insights: List[Dict[str, str]], final_risk_level: str) -> List[str]:
    ranked = rank_factor_insights(factor_insights)

    if final_risk_level == "Low":
        low_support = [
            item["label"]
            for item in ranked
            if item["level"] == "Low" and item["label"] in [
                "Systolic BP",
                "Diastolic BP",
                "Glucose",
                "ECG Stress Depression",
                "Has Diabetes",
                "Has Angina",
                "Chest Pain During Exercise",
                "Has Stroke",
                "Has Kidney Disease",
                "Smoker Status",
                "Cholesterol"
            ]
        ]
        return low_support[:4]

    primary = [
        item["label"]
        for item in ranked
        if item["level"] == "High"
    ]
    if primary:
        return primary[:6]

    moderate_primary = [
        item["label"]
        for item in ranked
        if item["level"] == "Moderate"
    ]
    return moderate_primary[:6]


def build_override_reasons(clinical_input: Dict[str, Any], lifestyle_input: Dict[str, Any]) -> List[Dict[str, str]]:
    reasons: List[Dict[str, str]] = []

    sbp = get_clinical_sbp(clinical_input)
    dbp = get_clinical_dbp(clinical_input)
    chol = safe_float(clinical_input.get("chol", 0))
    glucose = safe_float(clinical_input.get("glucose", 0))
    oldpeak = safe_float(clinical_input.get("oldpeak", 0))
    exang = safe_int(clinical_input.get("exang", 0))
    angina = normalize_text(get_lifestyle_angina(lifestyle_input))
    diabetes = normalize_text(get_lifestyle_diabetes(lifestyle_input))
    fbs = safe_int(clinical_input.get("fbs", 0))

    if glucose >= 180:
        reasons.append({"text": f"High glucose detected ({int(glucose)} mg/dL)", "severity": "High"})
    elif glucose >= 110:
        reasons.append({"text": f"Elevated glucose detected ({int(glucose)} mg/dL)", "severity": "Moderate"})

    if diabetes == "yes":
        reasons.append({"text": "Diabetes present", "severity": "High"})

    if fbs == 1:
        reasons.append({"text": "Abnormal fasting blood sugar present", "severity": "High"})

    if sbp >= 180:
        reasons.append({"text": f"Critical systolic BP detected ({int(sbp)} mmHg)", "severity": "High"})
    elif sbp >= 140:
        reasons.append({"text": f"Elevated systolic BP detected ({int(sbp)} mmHg)", "severity": "High"})
    elif sbp >= 120:
        reasons.append({"text": f"Borderline elevated systolic BP detected ({int(sbp)} mmHg)", "severity": "Moderate"})

    if dbp >= 120:
        reasons.append({"text": f"Critical diastolic BP detected ({int(dbp)} mmHg)", "severity": "High"})
    elif dbp >= 90:
        reasons.append({"text": f"Elevated diastolic BP detected ({int(dbp)} mmHg)", "severity": "High"})
    elif dbp >= 80:
        reasons.append({"text": f"Borderline elevated diastolic BP detected ({int(dbp)} mmHg)", "severity": "Moderate"})

    if chol >= 240:
        reasons.append({"text": f"High cholesterol detected ({int(chol)} mg/dL)", "severity": "High"})
    elif chol >= 200:
        reasons.append({"text": f"Elevated cholesterol detected ({int(chol)} mg/dL)", "severity": "Moderate"})

    if oldpeak >= 2:
        reasons.append({"text": f"Significant ECG stress depression detected ({oldpeak:.1f})", "severity": "High"})
    elif oldpeak >= 1:
        reasons.append({"text": f"Moderate ECG stress depression detected ({oldpeak:.1f})", "severity": "Moderate"})

    if angina == "yes":
        reasons.append({"text": "Angina present", "severity": "High"})

    if exang == 1:
        reasons.append({"text": "Chest pain during exercise present", "severity": "High"})

    high_reasons = [r for r in reasons if r["severity"] == "High"]
    moderate_reasons = [r for r in reasons if r["severity"] == "Moderate"]

    return (high_reasons + moderate_reasons)[:6]


def build_explanation_summary(
    final_risk_level: str,
    factor_insights: List[Dict[str, str]],
    final_score: float
) -> str:
    final_percent = to_percent(final_score)
    ranked = rank_factor_insights(factor_insights)

    dominant = [x["label"] for x in ranked if x["level"] == "High"][:4]
    secondary = [
        x["label"] for x in ranked
        if x["level"] == "Moderate" and x["label"] not in ["Physical Activity", "Sleep Hours", "Alcohol Consumption"]
    ][:3]

    if final_risk_level == "Low":
        low_support = [x["label"] for x in ranked if x["level"] == "Low"][:4]
        if not low_support:
            return (
                f"The final cardiovascular risk score is {final_percent}% and classified as Low. "
                f"No major high-severity contributor was identified in the current profile."
            )

        return (
            f"The final cardiovascular risk score is {final_percent}% and classified as Low. "
            f"The lower-risk profile is supported by {join_labels(low_support)} remaining within safer or controlled ranges."
        )

    if final_risk_level == "High":
        if dominant and secondary:
            return (
                f"The final cardiovascular risk score is {final_percent}% and classified as High. "
                f"The primary contributors are {join_labels(dominant)}. "
                f"Additional contributing factors include {join_labels(secondary)}. "
                f"This pattern reflects clinically important abnormalities that should not be ignored."
            )
        if dominant:
            return (
                f"The final cardiovascular risk score is {final_percent}% and classified as High. "
                f"The primary contributors are {join_labels(dominant)}. "
                f"These factors are sufficient to keep the case in a high-risk category."
            )

    if secondary:
        return (
            f"The final cardiovascular risk score is {final_percent}% and classified as Moderate. "
            f"The key contributing factors are {join_labels(secondary)}. "
            f"The case is not low risk because the present abnormalities are clinically meaningful."
        )

    contributors = get_primary_contributors(factor_insights, final_risk_level)
    if not contributors:
        return (
            f"The final cardiovascular risk score is {final_percent}% and classified as {final_risk_level}. "
            f"No dominant contributor was identified from the current profile."
        )

    return (
        f"The final cardiovascular risk score is {final_percent}% and classified as {final_risk_level}. "
        f"The main contributing factors are {join_labels(contributors)}."
    )


def build_all_candidate_explanations(
    factor_insights: List[Dict[str, str]],
    final_risk_level: str
) -> List[Dict[str, Any]]:
    ranked_items = rank_factor_insights(factor_insights)
    candidates: List[Dict[str, Any]] = []

    primary_high_labels = {
        "Systolic BP",
        "Diastolic BP",
        "Chest Pain During Exercise",
        "Has Angina",
        "ECG Stress Depression"
    }

    supporting_risk_labels = {
        "Glucose",
        "Has Diabetes",
        "Fasting Blood Sugar",
        "Cholesterol",
        "Heart Rate",
        "BMI",
        "Smoker Status",
        "Has Stroke",
        "Has Kidney Disease"
    }

    for item in ranked_items:
        label = item["label"]
        level = item["level"]
        value = item["value"]
        meaning = item["meaning"]
        weight = round(float(item.get("rank_score", 0.1)), 2)

        if final_risk_level == "Low":
            effect = "support_low" if level == "Low" else "increase"
        else:
            effect = "increase" if level in ["Moderate", "High"] else "support_low"

        if level == "High":
            impact_text = f"{label} was a major contributing factor to the current {final_risk_level.lower()}-risk result."
            description = f"Risk increased because {meaning.lower()}"
            priority = "High"
        elif level == "Moderate":
            impact_text = f"{label} was a key contributing factor to the current {final_risk_level.lower()}-risk result."
            description = f"Risk increased because {meaning.lower()}"
            priority = "Moderate"
        else:
            impact_text = f"{label} remained in a safer range and is not a dominant contributor in this case."
            description = f"{label} is currently not adding major risk burden."
            priority = "Low"

        if final_risk_level == "Low":
            if level == "Low":
                rule = f"IF {label.lower()} remains controlled THEN cardiovascular burden remains lower."
            else:
                rule = f"IF {label.lower()} becomes abnormal THEN cardiovascular risk can increase."
        else:
            if label in primary_high_labels and level == "High":
                rule = f"IF {label.lower()} is clearly abnormal THEN predicted cardiovascular risk remains {final_risk_level.lower()}."
            elif label == "Glucose":
                if level == "High":
                    rule = "IF glucose is clearly abnormal THEN the current cardiovascular risk profile is reinforced."
                elif level == "Moderate":
                    rule = "IF glucose is elevated THEN the current cardiovascular risk profile is reinforced."
                else:
                    rule = "IF glucose remains controlled THEN it does not add major metabolic-cardiovascular burden."
            elif label in supporting_risk_labels:
                if level == "High":
                    rule = f"IF {label.lower()} is abnormal THEN the current cardiovascular risk profile is reinforced."
                elif level == "Moderate":
                    rule = f"IF {label.lower()} is elevated THEN the current cardiovascular risk profile is reinforced."
                else:
                    rule = f"IF {label.lower()} remains controlled THEN it does not add major risk burden."
            else:
                if level == "High":
                    rule = f"IF {label.lower()} is abnormal THEN predicted cardiovascular risk remains {final_risk_level.lower()}."
                elif level == "Moderate":
                    rule = f"IF {label.lower()} is elevated THEN it adds supporting risk burden."
                else:
                    rule = f"IF {label.lower()} remains controlled THEN it does not add major risk burden."

        action = None
        if level in ["High", "Moderate"]:
            if label == "Glucose":
                possible_change = "Improve glucose control toward a safer range."
            elif label == "Has Diabetes":
                possible_change = "Strengthen diabetes control and follow-up."
            elif label == "Systolic BP":
                possible_change = "Reduce systolic BP toward a safer range."
            elif label == "Diastolic BP":
                possible_change = "Reduce diastolic BP toward a safer range."
            elif label == "ECG Stress Depression":
                possible_change = "Evaluate and reduce stress-related ECG abnormality."
            elif label == "Chest Pain During Exercise":
                possible_change = "Address exertional chest discomfort through clinical evaluation."
            elif label == "Has Angina":
                possible_change = "Address active angina through clinical follow-up."
            elif label == "Cholesterol":
                possible_change = "Improve cholesterol control toward a healthier range."
            elif label == "Smoker Status":
                possible_change = "Stop smoking to reduce cardiovascular burden."
            elif label == "Has Stroke":
                possible_change = "Maintain close vascular follow-up and strict risk control."
            elif label == "Has Kidney Disease":
                possible_change = "Manage kidney disease carefully with regular monitoring."
            elif label == "Physical Activity":
                possible_change = "Increase regular physical activity toward a healthier routine."
            elif label == "Sleep Hours":
                possible_change = "Regularize sleep duration toward a healthier pattern."
            elif label == "Alcohol Consumption":
                possible_change = "Reduce alcohol intake to support a healthier cardiovascular profile."
            elif label == "BMI":
                possible_change = "Reduce excess body weight through structured lifestyle management."
            elif label == "Heart Rate":
                possible_change = "Bring heart rate into a healthier resting range."
            elif label == "Fasting Blood Sugar":
                possible_change = "Improve fasting blood sugar control through closer metabolic management."
            else:
                possible_change = f"Improve {label.lower()} toward a healthier range or pattern."

            action = {
                "factor": label,
                "current_status": value,
                "possible_change": possible_change,
                "reason": f"{label} is contributing to the current risk profile.",
                "priority": priority,
                "weight": weight
            }

        candidates.append({
            "name": label,
            "level": level,
            "impact": weight,
            "impact_text": impact_text,
            "value": value,
            "effect": effect,
            "weight": weight,
            "description": description,
            "rule": rule,
            "action": action
        })

    return candidates


def build_shap_result(factor_insights: List[Dict[str, str]], final_risk_level: str) -> Dict[str, Any]:
    candidates = build_all_candidate_explanations(factor_insights, final_risk_level)

    if final_risk_level == "Low":
        ranked = sorted(
            [c for c in candidates if c["effect"] == "support_low"],
            key=lambda x: (level_rank(x["level"]), x["impact"]),
            reverse=True
        )
        summary = "The bar chart shows all currently relevant factors supporting the low-risk profile."
    else:
        ranked = sorted(
            [
                c for c in candidates
                if c["effect"] == "increase"
                and c["level"] in ["High", "Moderate"]
                and c["name"] not in ["Physical Activity", "Sleep Hours", "Alcohol Consumption"]
            ],
            key=lambda x: (level_rank(x["level"]), x["impact"]),
            reverse=True
        )
        summary = "The bar chart shows all current contributing factors to the present risk result."

    if not ranked:
        ranked = sorted(candidates, key=lambda x: (level_rank(x["level"]), x["impact"]), reverse=True)

    return {
        "image_base64": None,
        "summary": summary,
        "top_features": [
            {
                "name": item["name"],
                "impact": round(item["impact"], 2),
                "impact_text": item["impact_text"]
            }
            for item in ranked
        ]
    }


def build_lime_result(factor_insights: List[Dict[str, str]], final_risk_level: str) -> Dict[str, Any]:
    candidates = build_all_candidate_explanations(factor_insights, final_risk_level)

    if final_risk_level == "Low":
        ranked = sorted(
            [c for c in candidates if c["effect"] == "support_low"],
            key=lambda x: (level_rank(x["level"]), x["weight"]),
            reverse=True
        )
        summary = "These factors explain why the patient remained in the low-risk category."
    else:
        ranked = sorted(
            [
                c for c in candidates
                if c["effect"] == "increase"
                and c["level"] in ["High", "Moderate"]
                and c["name"] not in ["Physical Activity", "Sleep Hours", "Alcohol Consumption"]
            ],
            key=lambda x: (level_rank(x["level"]), x["weight"]),
            reverse=True
        )
        summary = "These factors explain why the patient reached the current risk category."

    if not ranked:
        ranked = sorted(candidates, key=lambda x: (level_rank(x["level"]), x["weight"]), reverse=True)

    return {
        "summary": summary,
        "features": [
            {
                "feature": item["name"],
                "value": item["value"],
                "effect": item["effect"],
                "weight": round(item["weight"], 2),
                "description": item["description"]
            }
            for item in ranked
        ]
    }


def build_anchor_result(factor_insights: List[Dict[str, str]], final_risk_level: str) -> Dict[str, Any]:
    candidates = build_all_candidate_explanations(factor_insights, final_risk_level)

    if final_risk_level == "Low":
        ranked = sorted(
            [c for c in candidates if c["effect"] == "support_low"],
            key=lambda x: (level_rank(x["level"]), x["impact"]),
            reverse=True
        )[:4]
        summary = "These if-then rules summarize the conditions that supported the current low-risk profile."
    else:
        ranked = sorted(
            [
                c for c in candidates
                if c["effect"] == "increase"
                and c["level"] in ["High", "Moderate"]
                and c["name"] not in ["Physical Activity", "Sleep Hours", "Alcohol Consumption"]
            ],
            key=lambda x: (level_rank(x["level"]), x["impact"]),
            reverse=True
        )[:4]
        summary = "These if-then rules summarize the conditions that support the current risk result."

    if not ranked:
        ranked = sorted(candidates, key=lambda x: (level_rank(x["level"]), x["impact"]), reverse=True)[:4]

    return {
        "summary": summary,
        "rules": [item["rule"] for item in ranked]
    }


def build_counterfactual_result(factor_insights: List[Dict[str, str]], final_risk_level: str) -> Dict[str, Any]:
    candidates = build_all_candidate_explanations(factor_insights, final_risk_level)

    actions = [
        c["action"] for c in candidates
        if c.get("action") is not None and c["name"] not in ["Physical Activity", "Sleep Hours", "Alcohol Consumption"]
    ]

    if final_risk_level == "Low":
        top_actions = [
            {
                "factor": "Maintain Current Healthy Profile",
                "current_status": "Stable",
                "possible_change": "Continue maintaining blood pressure, glucose, and lifestyle control.",
                "reason": "The present profile is supporting a lower-risk state.",
                "priority": "Low"
            }
        ]
        return {
            "final_risk_level": final_risk_level,
            "modifiable_factor_count": len(top_actions),
            "top_priority_actions": top_actions,
            "counterfactual_summary": (
                "The patient is currently in the low-risk range.\n"
                "The priority is to maintain the current healthy profile and continue regular monitoring."
            )
        }

    high_actions = sorted(
        [a for a in actions if a["priority"] == "High"],
        key=lambda x: (level_rank(x["priority"]), x.get("weight", 0)),
        reverse=True
    )
    moderate_actions = sorted(
        [a for a in actions if a["priority"] == "Moderate"],
        key=lambda x: (level_rank(x["priority"]), x.get("weight", 0)),
        reverse=True
    )

    top_actions = (high_actions + moderate_actions)[:3]

    summary_lines = [
        f"The patient is currently in the {final_risk_level.lower()}-risk range.",
        "The most important changes to reduce risk are listed below."
    ]

    for action in top_actions:
        summary_lines.append(f"- {action['possible_change']}")

    cleaned_actions = []
    for action in top_actions:
        item = dict(action)
        item.pop("weight", None)
        cleaned_actions.append(item)

    return {
        "final_risk_level": final_risk_level,
        "modifiable_factor_count": len(cleaned_actions),
        "top_priority_actions": cleaned_actions,
        "counterfactual_summary": "\n".join(summary_lines)
    }


def predict_case(clinical_input: Dict[str, Any], lifestyle_input: Dict[str, Any], patient_name: str = "Patient") -> Dict[str, Any]:
    scores = compute_branch_scores(clinical_input, lifestyle_input)
    factor_insights = rank_factor_insights(build_factor_insights(clinical_input, lifestyle_input))

    final_risk = base_risk_from_score(scores["final_score"])
    override_reasons = build_override_reasons(clinical_input, lifestyle_input)

    fusion_result = {
        "Clinical_Risk_Normalized": to_percent(scores["clinical_score"]),
        "Lifestyle_Risk_Normalized": to_percent(scores["lifestyle_score"]),
        "Base_Fusion_Risk_Percent": to_percent(scores["fusion_score"]),
        "Critical_Boost_Percent": to_percent(scores["critical_boost"]),
        "Final_Fusion_Risk_Percent": to_percent(scores["final_score"]),
        "Risk_Level": final_risk,
        "Priority_Level": final_risk,
        "Override_Reasons": override_reasons,
        "Explanation_Summary": build_explanation_summary(
            final_risk_level=final_risk,
            factor_insights=factor_insights,
            final_score=scores["final_score"]
        )
    }

    shap_result = build_shap_result(factor_insights, final_risk)
    lime_result = build_lime_result(factor_insights, final_risk)
    anchor_result = build_anchor_result(factor_insights, final_risk)
    counterfactual_result = build_counterfactual_result(factor_insights, final_risk)

    return {
        "patient_name": patient_name,
        "fusion_result": fusion_result,
        "factor_insights": factor_insights,
        "shap_result": shap_result,
        "lime_result": lime_result,
        "anchor_result": anchor_result,
        "counterfactual_result": counterfactual_result
    }