from typing import Dict, List


class RecommendationEngine:
    def __init__(self):
        pass

    def _add_unique(self, items: List[str], text: str):
        if text not in items:
            items.append(text)

    def _clinical_recommendations(self, clinical_input: Dict, final_risk_level: str) -> List[str]:
        recs = []

        systolic = float(clinical_input.get("trestbps", 0))
        diastolic = float(clinical_input.get("diaBP", 0))
        glucose = float(clinical_input.get("glucose", 0))
        chol = float(clinical_input.get("chol", 0))
        oldpeak = float(clinical_input.get("oldpeak", 0))
        exang = int(float(clinical_input.get("exang", 0)))
        smoker = int(float(clinical_input.get("Smkr", 0)))
        bmi = float(clinical_input.get("BMI", 0))
        heart_rate = float(clinical_input.get("heartRate", 0))
        fbs = int(float(clinical_input.get("fbs", 0)))
        age = float(clinical_input.get("age", 0))

        if systolic >= 160 or diastolic >= 100:
            self._add_unique(recs, "Seek prompt medical evaluation for severely elevated blood pressure.")
        elif systolic >= 140 or diastolic >= 90:
            self._add_unique(recs, "Monitor blood pressure regularly and work on blood pressure control under medical guidance.")

        if glucose >= 180 or fbs == 1:
            self._add_unique(recs, "Review blood glucose control and consider diabetic risk management with regular follow-up.")
        elif glucose >= 140:
            self._add_unique(recs, "Improve dietary control and monitor glucose levels consistently.")

        if chol >= 240:
            self._add_unique(recs, "Adopt a heart-healthy diet low in saturated fat and review cholesterol management.")
        elif chol >= 200:
            self._add_unique(recs, "Reduce oily and processed foods and monitor cholesterol through periodic testing.")

        if exang == 1 or oldpeak >= 2.5:
            self._add_unique(recs, "Discuss exertional chest discomfort or stress-related cardiac findings with a healthcare professional.")

        if smoker == 1:
            self._add_unique(recs, "Strongly consider smoking cessation to reduce cardiovascular strain and long-term risk.")

        if bmi >= 30:
            self._add_unique(recs, "Aim for gradual weight reduction through diet control and regular supervised physical activity.")
        elif bmi >= 25:
            self._add_unique(recs, "Maintain weight control with structured diet and routine exercise.")

        if heart_rate >= 110:
            self._add_unique(recs, "Track resting heart rate and reduce stress, stimulant intake, and other triggering habits.")

        if age >= 60 and final_risk_level in ["Moderate", "High"]:
            self._add_unique(recs, "Schedule periodic cardiovascular screening due to age-related risk increase.")

        return recs

    def _lifestyle_recommendations(self, lifestyle_input: Dict, final_risk_level: str) -> List[str]:
        recs = []

        general_health = str(lifestyle_input.get("GeneralHealth", "")).strip().lower()
        physical_activities = str(lifestyle_input.get("PhysicalActivities", "")).strip().lower()
        sleep_hours = float(lifestyle_input.get("SleepHours", 0))
        had_angina = str(lifestyle_input.get("HadAngina", "")).strip().lower()
        had_stroke = str(lifestyle_input.get("HadStroke", "")).strip().lower()
        had_diabetes = str(lifestyle_input.get("HadDiabetes", "")).strip().lower()
        had_kidney = str(lifestyle_input.get("HadKidneyDisease", "")).strip().lower()
        smoker_status = str(lifestyle_input.get("SmokerStatus", "")).strip().lower()
        difficulty_walking = str(lifestyle_input.get("DifficultyWalking", "")).strip().lower()
        physical_health_days = float(lifestyle_input.get("PhysicalHealthDays", 0))
        mental_health_days = float(lifestyle_input.get("MentalHealthDays", 0))
        bmi = float(lifestyle_input.get("BMI", 0))
        alcohol = str(lifestyle_input.get("AlcoholDrinkers", "")).strip().lower()

        if general_health in ["poor", "fair"]:
            self._add_unique(recs, "Improve overall health status through regular checkups, diet quality, and structured lifestyle correction.")

        if physical_activities == "no":
            self._add_unique(recs, "Increase physical activity gradually with walking or low-impact exercise on most days of the week.")

        if sleep_hours > 0 and sleep_hours < 6:
            self._add_unique(recs, "Improve sleep duration and sleep routine to support better cardiovascular recovery.")

        if had_angina == "yes":
            self._add_unique(recs, "Do not ignore chest-related symptoms and maintain regular cardiovascular follow-up.")

        if had_stroke == "yes":
            self._add_unique(recs, "Maintain close vascular and cardiovascular follow-up because stroke history increases long-term risk.")

        if had_diabetes == "yes":
            self._add_unique(recs, "Maintain blood sugar control with diet, medication adherence, and periodic monitoring.")

        if had_kidney == "yes":
            self._add_unique(recs, "Monitor renal health regularly because kidney disease can worsen cardiovascular outcomes.")

        if "current smoker" in smoker_status:
            self._add_unique(recs, "Quit smoking and avoid tobacco exposure to improve both vascular and cardiac health.")

        if difficulty_walking == "yes":
            self._add_unique(recs, "Use supervised and tolerable physical activity plans if mobility limitations are present.")

        if physical_health_days >= 10:
            self._add_unique(recs, "Review persistent physical health burden with a clinician if symptoms are frequent across the month.")

        if mental_health_days >= 10:
            self._add_unique(recs, "Address stress and mental health burden because long-term emotional strain can influence cardiovascular wellness.")

        if bmi >= 30:
            self._add_unique(recs, "Target sustainable lifestyle-based weight reduction with diet planning and activity modification.")
        elif bmi >= 25:
            self._add_unique(recs, "Work on weight maintenance and healthier food habits to avoid additional metabolic strain.")

        if alcohol == "yes" and final_risk_level == "High":
            self._add_unique(recs, "Limit alcohol intake and prioritize heart-protective lifestyle habits.")

        return recs

    def _priority_recommendations(self, risk_result: Dict) -> List[str]:
        recs = []

        final_risk_level = str(risk_result.get("final_risk_level", "Low"))
        priority_level = str(risk_result.get("priority_level", "Routine"))

        if final_risk_level == "High":
            self._add_unique(recs, "Seek formal cardiovascular evaluation soon because the overall risk pattern is high.")
        elif final_risk_level == "Moderate":
            self._add_unique(recs, "Plan follow-up assessment and lifestyle correction before risk escalates further.")
        else:
            self._add_unique(recs, "Continue preventive habits and periodic monitoring to maintain low cardiovascular risk.")

        if priority_level == "Urgent":
            self._add_unique(recs, "Prioritize early clinical review instead of relying only on lifestyle correction.")
        elif priority_level == "Attention":
            self._add_unique(recs, "Close monitoring and timely follow-up are recommended to prevent progression.")

        return recs

    def _build_recommendation_summary(self, final_risk_level: str, priority_level: str, recommendations: List[str]) -> str:
        if final_risk_level == "High":
            summary = f"The patient requires {priority_level.lower()} attention because the final risk level is High."
        elif final_risk_level == "Moderate":
            summary = f"The patient requires {priority_level.lower()} follow-up because the final risk level is Moderate."
        else:
            summary = f"The patient is currently in a Low risk category and should continue preventive care with {priority_level.lower()} monitoring."

        if recommendations:
            summary += f" Total personalized recommendation count: {len(recommendations)}."

        return summary

    def generate(self, clinical_input: Dict, lifestyle_input: Dict, fusion_result: Dict, risk_result: Dict) -> Dict:
        final_risk_level = str(risk_result.get("final_risk_level", "Low"))
        priority_level = str(risk_result.get("priority_level", "Routine"))

        recommendations = []
        recommendations.extend(self._clinical_recommendations(clinical_input, final_risk_level))
        recommendations.extend(self._lifestyle_recommendations(lifestyle_input, final_risk_level))
        recommendations.extend(self._priority_recommendations(risk_result))

        unique_recommendations = []
        for item in recommendations:
            if item not in unique_recommendations:
                unique_recommendations.append(item)

        summary = self._build_recommendation_summary(
            final_risk_level=final_risk_level,
            priority_level=priority_level,
            recommendations=unique_recommendations
        )

        return {
            "final_risk_level": final_risk_level,
            "priority_level": priority_level,
            "recommendation_summary": summary,
            "recommendations": unique_recommendations
        }


if __name__ == "__main__":
    from multimodal_fusion import MultimodalFusionModel
    from risk_stratification import RiskStratificationEngine

    fusion_model = MultimodalFusionModel()
    risk_engine = RiskStratificationEngine()
    recommendation_engine = RecommendationEngine()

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
    recommendation_result = recommendation_engine.generate(
        clinical_input=clinical_input,
        lifestyle_input=lifestyle_input,
        fusion_result=fusion_result,
        risk_result=risk_result
    )

    print("\n=== RECOMMENDATION ENGINE OUTPUT ===")
    for key, value in recommendation_result.items():
        print(f"{key}: {value}")