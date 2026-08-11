from typing import Dict, List


class RiskStratificationEngine:
    def __init__(self):
        self.low_upper = 0.30
        self.moderate_upper = 0.60

    def probability_to_percent(self, value: float) -> float:
        return round(float(value) * 100, 2)

    def stage_from_probability(self, prob: float) -> str:
        prob = float(prob)
        if prob < self.low_upper:
            return "Low"
        elif prob < self.moderate_upper:
            return "Moderate"
        return "High"

    def get_alerts(self, clinical_input: Dict, lifestyle_input: Dict, fusion_result: Dict) -> List[str]:
        alerts = []

        systolic = float(clinical_input.get("trestbps", 0))
        diastolic = float(clinical_input.get("diaBP", 0))
        glucose = float(clinical_input.get("glucose", 0))
        oldpeak = float(clinical_input.get("oldpeak", 0))
        exang = int(float(clinical_input.get("exang", 0)))
        smoker = int(float(clinical_input.get("Smkr", 0)))
        bmi = float(clinical_input.get("BMI", 0))
        age = float(clinical_input.get("age", 0))
        chol = float(clinical_input.get("chol", 0))
        heart_rate = float(clinical_input.get("heartRate", 0))

        had_diabetes = str(lifestyle_input.get("HadDiabetes", "")).strip().lower()
        had_angina = str(lifestyle_input.get("HadAngina", "")).strip().lower()
        had_stroke = str(lifestyle_input.get("HadStroke", "")).strip().lower()
        physical_activities = str(lifestyle_input.get("PhysicalActivities", "")).strip().lower()
        sleep_hours = float(lifestyle_input.get("SleepHours", 0))
        smoker_status = str(lifestyle_input.get("SmokerStatus", "")).strip().lower()
        general_health = str(lifestyle_input.get("GeneralHealth", "")).strip().lower()

        if systolic >= 180 or diastolic >= 120:
            alerts.append("Critical blood pressure level detected")

        elif systolic >= 160 or diastolic >= 100:
            alerts.append("Severely elevated blood pressure detected")

        elif systolic >= 140 or diastolic >= 90:
            alerts.append("Elevated blood pressure detected")

        if glucose >= 180:
            alerts.append("High glucose level detected")

        elif glucose >= 140:
            alerts.append("Borderline high glucose level detected")

        if exang == 1:
            alerts.append("Exercise-induced angina signal present")

        if oldpeak >= 2.5:
            alerts.append("Clinical stress-related ECG depression is elevated")

        if chol >= 240:
            alerts.append("High cholesterol level detected")

        if smoker == 1 or "current smoker" in smoker_status:
            alerts.append("Smoking-related cardiovascular risk is present")

        if bmi >= 30:
            alerts.append("Obesity-related cardiovascular risk is present")

        elif bmi >= 25:
            alerts.append("Excess body weight may contribute to cardiovascular risk")

        if had_diabetes == "yes":
            alerts.append("Diabetes history increases cardiovascular risk")

        if had_angina == "yes":
            alerts.append("History of angina-related symptoms is present")

        if had_stroke == "yes":
            alerts.append("Stroke history indicates elevated cardiovascular vulnerability")

        if physical_activities == "no":
            alerts.append("Low physical activity pattern detected")

        if sleep_hours > 0 and sleep_hours < 6:
            alerts.append("Low sleep duration may increase health risk")

        if general_health in ["fair", "poor"]:
            alerts.append("Self-reported general health indicates added concern")

        if heart_rate >= 110:
            alerts.append("Elevated heart rate detected")

        if age >= 60:
            alerts.append("Older age contributes to overall cardiovascular risk")

        final_stage = str(fusion_result.get("final_stage", "Low"))
        if final_stage == "High" and "Critical blood pressure level detected" not in alerts:
            alerts.append("Overall hybrid assessment indicates high cardiovascular risk")

        return alerts

    def get_priority_level(self, clinical_input: Dict, fusion_result: Dict) -> str:
        final_stage = str(fusion_result.get("final_stage", "Low"))

        systolic = float(clinical_input.get("trestbps", 0))
        diastolic = float(clinical_input.get("diaBP", 0))
        glucose = float(clinical_input.get("glucose", 0))
        exang = int(float(clinical_input.get("exang", 0)))
        oldpeak = float(clinical_input.get("oldpeak", 0))

        if systolic >= 180 or diastolic >= 120:
            return "Urgent"

        severe_flag = (
            systolic >= 160 or
            diastolic >= 100 or
            glucose >= 180 or
            exang == 1 or
            oldpeak >= 2.5
        )

        moderate_flag = (
            systolic >= 140 or
            diastolic >= 90 or
            glucose >= 140
        )

        if final_stage == "High" or severe_flag:
            return "Urgent"

        if final_stage == "Moderate" or moderate_flag:
            return "Attention"

        return "Routine"

    def build_assessment_summary(self, fusion_result: Dict, priority_level: str, alerts: List[str]) -> str:
        clinical_stage = fusion_result.get("clinical_stage", "Low")
        lifestyle_stage = fusion_result.get("lifestyle_stage", "Low")
        final_stage = fusion_result.get("final_stage", "Low")

        if final_stage == "High":
            summary = (
                f"Clinical risk is {clinical_stage} and lifestyle risk is {lifestyle_stage}. "
                f"The final hybrid assessment places the patient in the High risk category "
                f"with {priority_level} priority."
            )
        elif final_stage == "Moderate":
            summary = (
                f"Clinical risk is {clinical_stage} and lifestyle risk is {lifestyle_stage}. "
                f"The final hybrid assessment places the patient in the Moderate risk category "
                f"with {priority_level} priority."
            )
        else:
            summary = (
                f"Clinical risk is {clinical_stage} and lifestyle risk is {lifestyle_stage}. "
                f"The final hybrid assessment places the patient in the Low risk category "
                f"with {priority_level} priority."
            )

        if alerts:
            summary += f" Key concern count: {len(alerts)}."

        return summary

    def stratify(self, clinical_input: Dict, lifestyle_input: Dict, fusion_result: Dict) -> Dict:
        clinical_prob = float(fusion_result.get("clinical_probability", 0.0))
        lifestyle_prob = float(fusion_result.get("lifestyle_probability", 0.0))
        final_prob = float(fusion_result.get("final_probability", 0.0))

        clinical_level = self.stage_from_probability(clinical_prob)
        lifestyle_level = self.stage_from_probability(lifestyle_prob)
        final_level = str(fusion_result.get("final_stage", self.stage_from_probability(final_prob)))

        alerts = self.get_alerts(clinical_input, lifestyle_input, fusion_result)
        priority_level = self.get_priority_level(clinical_input, fusion_result)
        assessment_summary = self.build_assessment_summary(fusion_result, priority_level, alerts)

        return {
            "clinical_risk_score": self.probability_to_percent(clinical_prob),
            "lifestyle_risk_score": self.probability_to_percent(lifestyle_prob),
            "final_fusion_risk_score": self.probability_to_percent(final_prob),
            "clinical_risk_level": clinical_level,
            "lifestyle_risk_level": lifestyle_level,
            "final_risk_level": final_level,
            "priority_level": priority_level,
            "alerts": alerts,
            "assessment_summary": assessment_summary
        }


if __name__ == "__main__":
    from multimodal_fusion import MultimodalFusionModel

    fusion_model = MultimodalFusionModel()
    risk_engine = RiskStratificationEngine()

    clinical_input = {
        "sex": 1,
        "age": 32,
        "Smkr": 0,
        "oldpeak": 0.0,
        "fbs": 0,
        "cp": 0,
        "restecg": 0,
        "exang": 0,
        "chol": 225,
        "trestbps": 190,
        "diaBP": 140,
        "BMI": 28.5,
        "heartRate": 82,
        "glucose": 100
    }

    lifestyle_input = {
        "State": "California",
        "Sex": "Male",
        "GeneralHealth": "Fair",
        "PhysicalHealthDays": 0,
        "MentalHealthDays": 0,
        "LastCheckupTime": "Within past year",
        "PhysicalActivities": "No",
        "SleepHours": 6,
        "HadAngina": "No",
        "HadStroke": "No",
        "HadDiabetes": "No",
        "HadKidneyDisease": "No",
        "DifficultyWalking": "No",
        "SmokerStatus": "Never smoked",
        "AgeCategory": "Age 30 to 34",
        "HeightInMeters": 1.70,
        "WeightInKilograms": 82.0,
        "BMI": 28.5,
        "AlcoholDrinkers": "No",
        "FluVaxLast12": "No",
        "PneumoVaxEver": "No"
    }

    fusion_result = fusion_model.predict(clinical_input, lifestyle_input)
    risk_result = risk_engine.stratify(clinical_input, lifestyle_input, fusion_result)

    print("\n=== RISK STRATIFICATION OUTPUT ===")
    for key, value in risk_result.items():
        print(f"{key}: {value}")