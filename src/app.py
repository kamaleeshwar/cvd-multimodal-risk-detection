import os
import json
import sqlite3
import warnings
import logging
import contextlib
import importlib
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

import multimodal_fusion
import risk_stratification
import explain_shap
import explain_lime
import explain_anchors
import recommendation_engine

importlib.reload(multimodal_fusion)
importlib.reload(risk_stratification)
importlib.reload(explain_shap)
importlib.reload(explain_lime)
importlib.reload(explain_anchors)
importlib.reload(recommendation_engine)

from multimodal_fusion import MultimodalFusionModel
from risk_stratification import RiskStratificationEngine
from explain_shap import ShapExplainerEngine
from explain_lime import LimeExplainerEngine
from explain_anchors import AnchorExplainerEngine
from recommendation_engine import RecommendationEngine

warnings.filterwarnings("ignore")
logging.getLogger("streamlit").setLevel(logging.ERROR)
logging.getLogger("py.warnings").setLevel(logging.ERROR)
os.environ["STREAMLIT_SUPPRESS_CONFIG_WARNINGS"] = "1"
os.environ["PYTHONWARNINGS"] = "ignore"

st.set_page_config(
    page_title="Cardiovascular Risk Clinical Dashboard",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "hospital_records.db"

st.markdown(
    """
    <style>
    :root {
        --bg-main: #060606;
        --bg-panel: #101010;
        --bg-card: #141414;
        --bg-input: #1b1d27;
        --border: #2a2a2a;
        --text-main: #f5f5f5;
        --text-soft: #b9b9b9;
        --success-bg: #103624;
        --success-text: #d8ffe7;
        --warn-bg: #3f2e13;
        --warn-text: #ffe7a1;
        --danger-bg: #431818;
        --danger-text: #ffd4d4;
        --accent: #ffffff;
    }

    .stApp, [data-testid="stAppViewContainer"] {
        background: var(--bg-main) !important;
    }

    section[data-testid="stSidebar"] {
        background: #0b0b0b !important;
        border-right: 1px solid var(--border) !important;
    }

    section[data-testid="stSidebar"] * {
        color: var(--text-main) !important;
    }

    html, body, [class*="css"] {
        color: var(--text-main) !important;
    }

    .block-container {
        padding-top: 1rem;
        padding-bottom: 2rem;
        max-width: 1450px;
    }

    .hero-box {
        background: var(--bg-panel);
        border: 1px solid var(--border);
        border-radius: 18px;
        padding: 1.2rem 1.4rem;
        margin-bottom: 1rem;
    }

    .hero-title {
        font-size: 2rem;
        font-weight: 700;
        color: #ffffff;
        margin-bottom: 0.2rem;
    }

    .hero-subtitle {
        color: var(--text-soft);
        font-size: 1rem;
    }

    [data-testid="stMetric"] {
        background: var(--bg-card) !important;
        border: 1px solid var(--border) !important;
        border-radius: 16px !important;
        padding: 0.95rem !important;
    }

    div[data-baseweb="input"], div[data-baseweb="select"] {
        background: var(--bg-input) !important;
        border: 1px solid var(--border) !important;
        border-radius: 10px !important;
    }

    div[data-baseweb="input"] input,
    div[data-baseweb="select"] * {
        color: #ffffff !important;
    }

    .stButton > button, .stFormSubmitButton > button {
        background: #1d1d1d !important;
        color: #ffffff !important;
        border: 1px solid var(--border) !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
        height: 48px !important;
    }

    .stButton > button:hover, .stFormSubmitButton > button:hover {
        background: #2a2a2a !important;
    }

    .risk-high, .risk-moderate, .risk-low {
        display: inline-block;
        border-radius: 999px;
        padding: 0.45rem 0.9rem;
        font-weight: 700;
        margin-top: 0.2rem;
    }

    .risk-high {
        background: var(--danger-bg);
        color: var(--danger-text);
        border: 1px solid #5a2323;
    }

    .risk-moderate {
        background: var(--warn-bg);
        color: var(--warn-text);
        border: 1px solid #5e4718;
    }

    .risk-low {
        background: var(--success-bg);
        color: var(--success-text);
        border: 1px solid #1d4a31;
    }

    .attention-high, .attention-medium, .attention-low {
        border-radius: 14px;
        padding: 1rem 1.1rem;
        margin-bottom: 1rem;
        font-weight: 700;
    }

    .attention-high {
        background: var(--danger-bg);
        color: var(--danger-text);
        border: 1px solid #5a2323;
    }

    .attention-medium {
        background: var(--warn-bg);
        color: var(--warn-text);
        border: 1px solid #5e4718;
    }

    .attention-low {
        background: #113322;
        color: #dbffe9;
        border: 1px solid #1f5840;
    }

    .tag {
        display: inline-block;
        background: #1a1a1a;
        border: 1px solid var(--border);
        border-radius: 999px;
        padding: 0.35rem 0.75rem;
        margin: 0.15rem 0.35rem 0.15rem 0;
        color: #f0f0f0;
        font-size: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


REQUIRED_DB_COLUMNS = {
    "id": "INTEGER PRIMARY KEY AUTOINCREMENT",
    "created_at": "TEXT",
    "patient_id": "TEXT",
    "patient_name": "TEXT",
    "age": "INTEGER",
    "sex": "TEXT",
    "clinical_probability": "REAL",
    "lifestyle_probability": "REAL",
    "final_probability": "REAL",
    "clinical_risk": "TEXT",
    "lifestyle_risk": "TEXT",
    "final_risk": "TEXT",
    "priority_level": "TEXT",
    "clinical_json": "TEXT",
    "lifestyle_json": "TEXT",
    "fusion_json": "TEXT",
    "risk_json": "TEXT",
    "shap_json": "TEXT",
    "lime_json": "TEXT",
    "anchor_json": "TEXT",
    "recommendation_json": "TEXT",
}


def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS patient_assessments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT,
            patient_id TEXT,
            patient_name TEXT,
            age INTEGER,
            sex TEXT,
            clinical_probability REAL,
            lifestyle_probability REAL,
            final_probability REAL,
            clinical_risk TEXT,
            lifestyle_risk TEXT,
            final_risk TEXT,
            priority_level TEXT,
            clinical_json TEXT,
            lifestyle_json TEXT,
            fusion_json TEXT,
            risk_json TEXT,
            shap_json TEXT,
            lime_json TEXT,
            anchor_json TEXT,
            recommendation_json TEXT
        )
        """
    )
    conn.commit()

    cur.execute("PRAGMA table_info(patient_assessments)")
    existing_columns = {row[1] for row in cur.fetchall()}

    for col_name, col_type in REQUIRED_DB_COLUMNS.items():
        if col_name not in existing_columns and col_name != "id":
            cur.execute(f"ALTER TABLE patient_assessments ADD COLUMN {col_name} {col_type}")

    conn.commit()
    conn.close()


def get_next_patient_id() -> str:
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT patient_id FROM patient_assessments ORDER BY id DESC LIMIT 1")
    row = cur.fetchone()
    conn.close()

    if not row or not row[0]:
        return "PT-001"

    last_id = str(row[0]).strip()
    try:
        number = int(last_id.replace("PT-", ""))
        return f"PT-{number + 1:03d}"
    except ValueError:
        return "PT-001"


def safe_float(value, default=0.0):
    try:
        return float(value)
    except Exception:
        return default


def safe_int(value, default=0):
    try:
        return int(float(value))
    except Exception:
        return default


def get_fusion_probability(result: dict, *keys) -> float:
    for key in keys:
        if key in result and result.get(key) is not None:
            return safe_float(result.get(key), 0.0)
    return 0.0


def get_result_text(result: dict, *keys, default=""):
    for key in keys:
        value = result.get(key)
        if value not in [None, ""]:
            return value
    return default


def save_assessment_to_db(
    patient_info: dict,
    clinical_sample: dict,
    lifestyle_sample: dict,
    fusion_result: dict,
    risk_result: dict,
    shap_result: dict,
    lime_result: dict,
    anchor_result: dict,
    recommendation_result: dict,
):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    clinical_probability = get_fusion_probability(
        fusion_result,
        "clinical_probability",
        "clinical_prob",
    )
    lifestyle_probability = get_fusion_probability(
        fusion_result,
        "lifestyle_probability",
        "lifestyle_prob",
    )
    final_probability = get_fusion_probability(
        fusion_result,
        "final_probability",
        "final_fusion_risk",
        "fusion_probability",
        "final_prob",
    )

    clinical_risk = get_result_text(
        fusion_result,
        "clinical_stage",
        "clinical_risk",
        default=get_result_text(risk_result, "clinical_risk_level", default=""),
    )
    lifestyle_risk = get_result_text(
        fusion_result,
        "lifestyle_stage",
        "lifestyle_risk",
        default=get_result_text(risk_result, "lifestyle_risk_level", default=""),
    )
    final_risk = get_result_text(
        fusion_result,
        "final_stage",
        "final_risk",
        default=get_result_text(risk_result, "final_risk_level", default=""),
    )

    cur.execute(
        """
        INSERT INTO patient_assessments (
            created_at, patient_id, patient_name, age, sex,
            clinical_probability, lifestyle_probability, final_probability,
            clinical_risk, lifestyle_risk, final_risk, priority_level,
            clinical_json, lifestyle_json, fusion_json, risk_json,
            shap_json, lime_json, anchor_json, recommendation_json
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            patient_info.get("patient_id", ""),
            patient_info.get("patient_name", ""),
            safe_int(patient_info.get("age", 0)),
            patient_info.get("sex", ""),
            clinical_probability,
            lifestyle_probability,
            final_probability,
            clinical_risk,
            lifestyle_risk,
            final_risk,
            get_result_text(risk_result, "priority_level", default=""),
            json.dumps(clinical_sample),
            json.dumps(lifestyle_sample),
            json.dumps(fusion_result),
            json.dumps(risk_result),
            json.dumps(shap_result),
            json.dumps(lime_result),
            json.dumps(anchor_result),
            json.dumps(recommendation_result),
        ),
    )
    conn.commit()
    conn.close()


def get_recent_assessments(limit: int = 50) -> pd.DataFrame:
    conn = sqlite3.connect(DB_PATH)
    query = f"""
        SELECT
            id,
            created_at AS assessment_time,
            patient_id,
            patient_name,
            age,
            sex,
            ROUND(COALESCE(clinical_probability, 0), 4) AS clinical_probability,
            ROUND(COALESCE(lifestyle_probability, 0), 4) AS lifestyle_probability,
            ROUND(COALESCE(final_probability, 0), 4) AS final_probability,
            clinical_risk,
            lifestyle_risk,
            final_risk,
            priority_level
        FROM patient_assessments
        ORDER BY id DESC
        LIMIT {limit}
    """
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df


def get_assessment_by_id(record_id: int) -> pd.DataFrame:
    conn = sqlite3.connect(DB_PATH)
    query = "SELECT * FROM patient_assessments WHERE id = ?"
    df = pd.read_sql_query(query, conn, params=(record_id,))
    conn.close()
    return df


def delete_assessments_by_ids(record_ids):
    if not record_ids:
        return
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    placeholders = ",".join(["?"] * len(record_ids))
    cur.execute(f"DELETE FROM patient_assessments WHERE id IN ({placeholders})", record_ids)
    conn.commit()
    conn.close()


def load_system():
    with open(os.devnull, "w") as f, contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
        return {
            "fusion": MultimodalFusionModel(),
            "risk": RiskStratificationEngine(),
            "shap": ShapExplainerEngine(),
            "lime": LimeExplainerEngine(),
            "anchor": AnchorExplainerEngine(),
            "recommendation": RecommendationEngine(),
        }


def get_risk_badge_html(risk_level: str) -> str:
    risk_level = str(risk_level or "Low")
    if "High" in risk_level:
        return f'<span class="risk-high">{risk_level}</span>'
    if "Moderate" in risk_level:
        return f'<span class="risk-moderate">{risk_level}</span>'
    return f'<span class="risk-low">{risk_level}</span>'


def render_header():
    st.markdown(
        """
        <div class="hero-box">
            <div class="hero-title">Cardiovascular Risk Clinical Dashboard</div>
            <div class="hero-subtitle">
                Hybrid multimodal cardiovascular screening with explainable AI and recommendation support.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_probability(prob: float) -> str:
    try:
        return f"{float(prob) * 100:.2f}%"
    except Exception:
        return "0.00%"


def normalize_smoker_status(value: str) -> str:
    mapping = {
        "Never smoked": "Never smoked",
        "Former smoker": "Former smoker",
        "Current smoker": "Current smoker - now smokes every day",
        "Every day": "Current smoker - now smokes every day",
        "Some days": "Current smoker - now smokes some days",
    }
    return mapping.get(value, value)


def show_tags(tags):
    if not tags:
        return
    html = "".join([f'<span class="tag">{str(tag)}</span>' for tag in tags])
    st.markdown(html, unsafe_allow_html=True)


def reset_current_assessment():
    for key in [
        "fusion_result",
        "risk_result",
        "shap_result",
        "lime_result",
        "anchor_result",
        "recommendation_result",
        "patient_info",
        "clinical_sample",
        "lifestyle_sample",
    ]:
        st.session_state[key] = None


def safe_json_loads(value):
    try:
        return json.loads(value) if value else {}
    except Exception:
        return {}


def load_record_into_session(detail_row: pd.Series):
    for key, session_key in [
        ("fusion_json", "fusion_result"),
        ("risk_json", "risk_result"),
        ("shap_json", "shap_result"),
        ("lime_json", "lime_result"),
        ("anchor_json", "anchor_result"),
        ("recommendation_json", "recommendation_result"),
        ("clinical_json", "clinical_sample"),
        ("lifestyle_json", "lifestyle_sample"),
    ]:
        st.session_state[session_key] = safe_json_loads(detail_row.get(key, "{}"))

    st.session_state.patient_info = {
        "patient_id": detail_row.get("patient_id", ""),
        "patient_name": detail_row.get("patient_name", ""),
        "age": safe_int(detail_row.get("age", 0)),
        "sex": detail_row.get("sex", ""),
    }


def get_attention_banner(risk_level: str, priority_level: str) -> str:
    if risk_level == "High" or priority_level == "Urgent":
        return '<div class="attention-high">This case requires urgent clinical attention.</div>'
    if risk_level == "Moderate" or priority_level == "Attention":
        return '<div class="attention-medium">This case requires closer monitoring and follow-up.</div>'
    return '<div class="attention-low">This case is currently low risk with routine monitoring advised.</div>'


def ensure_alerts_list(risk_result: dict):
    if "alerts" not in risk_result or not isinstance(risk_result.get("alerts"), list):
        risk_result["alerts"] = []
    return risk_result


def apply_app_level_safety_override(clinical_sample: dict, fusion_result: dict, risk_result: dict):
    risk_result = ensure_alerts_list(risk_result)

    systolic = safe_float(clinical_sample.get("trestbps", 0))
    diastolic = safe_float(clinical_sample.get("diaBP", 0))
    glucose = safe_float(clinical_sample.get("glucose", 0))
    exang = safe_int(clinical_sample.get("exang", 0))
    oldpeak = safe_float(clinical_sample.get("oldpeak", 0))
    had_stroke = safe_int(clinical_sample.get("HadStroke", 0))
    had_kidney = safe_int(clinical_sample.get("HadKidneyDisease", 0))

    if systolic >= 180 or diastolic >= 120:
        fusion_result["final_stage"] = "High"
        fusion_result["final_probability"] = max(get_fusion_probability(fusion_result, "final_probability", "final_fusion_risk", "fusion_probability"), 0.75)
        risk_result["final_risk_level"] = "High"
        risk_result["priority_level"] = "Urgent"
        if "Critical blood pressure level detected" not in risk_result["alerts"]:
            risk_result["alerts"].insert(0, "Critical blood pressure level detected")

    elif (
        systolic >= 160 or
        diastolic >= 100 or
        glucose >= 180 or
        exang == 1 or
        oldpeak >= 2.5 or
        had_stroke == 1 or
        had_kidney == 1
    ):
        fusion_result["final_stage"] = "High"
        fusion_result["final_probability"] = max(get_fusion_probability(fusion_result, "final_probability", "final_fusion_risk", "fusion_probability"), 0.70)
        risk_result["final_risk_level"] = "High"
        risk_result["priority_level"] = "Urgent"

        if (systolic >= 160 or diastolic >= 100) and "Severely elevated blood pressure detected" not in risk_result["alerts"]:
            risk_result["alerts"].insert(0, "Severely elevated blood pressure detected")
        if had_stroke == 1 and "History of stroke increases cardiovascular risk" not in risk_result["alerts"]:
            risk_result["alerts"].append("History of stroke increases cardiovascular risk")
        if had_kidney == 1 and "Kidney disease is a major cardiovascular risk factor" not in risk_result["alerts"]:
            risk_result["alerts"].append("Kidney disease is a major cardiovascular risk factor")

    return fusion_result, risk_result


def get_metric_value(risk_result: dict, *keys, percent=False):
    value = 0.0
    for key in keys:
        if key in risk_result and risk_result.get(key) is not None:
            value = safe_float(risk_result.get(key), 0.0)
            break
    if percent:
        return f"{value:.2f}%"
    return value


default_state = {
    "fusion_result": None,
    "risk_result": None,
    "shap_result": None,
    "lime_result": None,
    "anchor_result": None,
    "recommendation_result": None,
    "patient_info": None,
    "clinical_sample": None,
    "lifestyle_sample": None,
}
for key, value in default_state.items():
    if key not in st.session_state:
        st.session_state[key] = value

init_db()
system = load_system()

with st.sidebar:
    st.markdown("## Clinical Navigation")
    page = st.radio(
        "Go to",
        [
            "Patient Assessment",
            "Assessment Summary",
            "Explainability & Recommendations",
            "Recent Records",
        ],
        index=0,
    )
    st.markdown("---")
    st.success("System ready")
    st.caption("Hybrid screening engine loaded.")

render_header()

if page == "Patient Assessment":
    st.subheader("Patient Registration and Assessment")

    with st.container(border=True):
        with st.form("patient_form"):
            st.markdown("### Patient Identity")
            p1, p2, p3 = st.columns(3)
            with p1:
                patient_id = st.text_input("Patient ID", value=get_next_patient_id())
            with p2:
                patient_name = st.text_input("Patient Name", value="")
            with p3:
                sex_text = st.selectbox("Sex", ["Male", "Female"])

            st.markdown("### Clinical Parameters")
            c1, c2, c3, c4 = st.columns(4)

            with c1:
                age = st.number_input("Age", 18, 100, 52)
                smkr = st.selectbox("Clinical Smoking Flag", ["No", "Yes"])
                bmi = st.number_input("BMI", 10.0, 60.0, 28.5)
                oldpeak = st.number_input("Oldpeak", 0.0, 10.0, 1.3)

            with c2:
                trestbps = st.number_input("Resting Systolic BP", 80.0, 250.0, 145.0)
                diaBP = st.number_input("Diastolic BP", 40.0, 150.0, 92.0)
                heartRate = st.number_input("Heart Rate", 30.0, 220.0, 82.0)
                chol = st.number_input("Cholesterol", 50.0, 500.0, 225.0)

            with c3:
                glucose = st.number_input("Glucose", 40.0, 400.0, 118.0)
                cp = st.selectbox("Chest Pain Type", [0, 1, 2, 3], index=1)
                restecg = st.selectbox("Rest ECG", [0, 1, 2], index=0)
                exang = st.selectbox("Exercise-induced Angina", ["No", "Yes"])

            with c4:
                fbs = st.selectbox("Fasting Blood Sugar Flag", ["No", "Yes"])
                had_angina = st.selectbox("Had Angina", ["No", "Yes"], index=0)
                had_diabetes = st.selectbox("Had Diabetes", ["No", "Yes"], index=0)
                had_stroke = st.selectbox("Had Stroke", ["No", "Yes"], index=0)
                had_kidney = st.selectbox("Had Kidney Disease", ["No", "Yes"], index=0)

            st.markdown("### Lifestyle Parameters")
            l1, l2 = st.columns(2)

            with l1:
                PhysicalActivities = st.selectbox("Physical Activities", ["Yes", "No"], index=0)
                SleepHours = st.number_input("Sleep Hours", 0.0, 24.0, 6.5)

            with l2:
                SmokerStatus = st.selectbox(
                    "Smoker Status",
                    ["Never smoked", "Former smoker", "Current smoker", "Every day", "Some days"],
                    index=1,
                )
                AlcoholDrinkers = st.selectbox("Alcohol Drinkers", ["No", "Yes"], index=0)

            a1, a2 = st.columns(2)
            with a1:
                submitted = st.form_submit_button("Run Risk Assessment", use_container_width=True)
            with a2:
                clear_requested = st.form_submit_button("Clear Current Result", use_container_width=True)

    if clear_requested:
        reset_current_assessment()
        st.success("Current assessment cleared.")

    if submitted:
        clinical_sample = {
            "age": age,
            "sex": 1 if sex_text == "Male" else 0,
            "Smkr": 1 if smkr == "Yes" else 0,
            "trestbps": trestbps,
            "diaBP": diaBP,
            "chol": chol,
            "glucose": glucose,
            "BMI": bmi,
            "oldpeak": oldpeak,
            "exang": 1 if exang == "Yes" else 0,
            "fbs": 1 if fbs == "Yes" else 0,
            "cp": cp,
            "restecg": restecg,
            "heartRate": heartRate,
            "HadAngina": 1 if had_angina == "Yes" else 0,
            "HadDiabetes": 1 if had_diabetes == "Yes" else 0,
            "HadStroke": 1 if had_stroke == "Yes" else 0,
            "HadKidneyDisease": 1 if had_kidney == "Yes" else 0,
        }

        lifestyle_sample = {
            "Sex": sex_text,
            "PhysicalActivities": PhysicalActivities,
            "SleepHours": SleepHours,
            "SmokerStatus": normalize_smoker_status(SmokerStatus),
            "AlcoholDrinkers": AlcoholDrinkers,
            "HadAngina": had_angina,
            "HadDiabetes": had_diabetes,
            "BMI": bmi,
        }

        patient_info = {
            "patient_id": patient_id,
            "patient_name": patient_name.strip(),
            "age": age,
            "sex": sex_text,
        }

        with st.spinner("Running hybrid cardiovascular risk analysis..."):
            with open(os.devnull, "w") as f, contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
                fusion_result = system["fusion"].predict(clinical_sample, lifestyle_sample)
                risk_result = system["risk"].stratify(clinical_sample, lifestyle_sample, fusion_result)

                fusion_result, risk_result = apply_app_level_safety_override(
                    clinical_sample, fusion_result, risk_result
                )

                shap_result = system["shap"].explain(clinical_sample, lifestyle_sample)
                lime_result = system["lime"].explain(clinical_sample, lifestyle_sample)
                anchor_result = system["anchor"].explain(clinical_sample, lifestyle_sample)
                recommendation_result = system["recommendation"].generate(
                    clinical_input=clinical_sample,
                    lifestyle_input=lifestyle_sample,
                    fusion_result=fusion_result,
                    risk_result=risk_result,
                )

        st.session_state.fusion_result = fusion_result
        st.session_state.risk_result = risk_result
        st.session_state.shap_result = shap_result
        st.session_state.lime_result = lime_result
        st.session_state.anchor_result = anchor_result
        st.session_state.recommendation_result = recommendation_result
        st.session_state.patient_info = patient_info
        st.session_state.clinical_sample = clinical_sample
        st.session_state.lifestyle_sample = lifestyle_sample

        save_assessment_to_db(
            patient_info,
            clinical_sample,
            lifestyle_sample,
            fusion_result,
            risk_result,
            shap_result,
            lime_result,
            anchor_result,
            recommendation_result,
        )

        st.success("Assessment completed successfully. Open the summary and explainability pages from the sidebar.")

elif page == "Assessment Summary":
    st.subheader("Assessment Summary")

    if st.session_state.fusion_result is None or st.session_state.risk_result is None:
        st.info("Run a patient assessment first or load one from Recent Records.")
    else:
        fusion_result = st.session_state.fusion_result or {}
        risk_result = ensure_alerts_list(st.session_state.risk_result or {})
        patient_info = st.session_state.patient_info or {}
        recommendation_result = st.session_state.recommendation_result or {}

        final_risk_level = get_result_text(risk_result, "final_risk_level", default=get_result_text(fusion_result, "final_stage", default="Low"))
        priority_level = get_result_text(risk_result, "priority_level", default="Routine")

        st.markdown(
            get_attention_banner(final_risk_level, priority_level),
            unsafe_allow_html=True,
        )

        clinical_score = get_metric_value(risk_result, "clinical_risk_score", percent=True)
        lifestyle_score = get_metric_value(risk_result, "lifestyle_risk_score", percent=True)
        final_score = get_metric_value(risk_result, "final_fusion_risk_score", percent=True)

        if clinical_score == "0.00%":
            clinical_score = format_probability(get_fusion_probability(fusion_result, "clinical_probability", "clinical_prob"))
        if lifestyle_score == "0.00%":
            lifestyle_score = format_probability(get_fusion_probability(fusion_result, "lifestyle_probability", "lifestyle_prob"))
        if final_score == "0.00%":
            final_score = format_probability(get_fusion_probability(fusion_result, "final_probability", "final_fusion_risk", "fusion_probability", "final_prob"))

        top1, top2, top3 = st.columns(3)
        with top1:
            st.metric("Clinical Risk Score", clinical_score)
        with top2:
            st.metric("Lifestyle Risk Score", lifestyle_score)
        with top3:
            st.metric("Final Fusion Risk Score", final_score)

        clinical_risk_level = get_result_text(risk_result, "clinical_risk_level", default=get_result_text(fusion_result, "clinical_stage", default="Low"))
        lifestyle_risk_level = get_result_text(risk_result, "lifestyle_risk_level", default=get_result_text(fusion_result, "lifestyle_stage", default="Low"))

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("### Clinical Risk")
            st.markdown(get_risk_badge_html(clinical_risk_level), unsafe_allow_html=True)
        with c2:
            st.markdown("### Lifestyle Risk")
            st.markdown(get_risk_badge_html(lifestyle_risk_level), unsafe_allow_html=True)
        with c3:
            st.markdown("### Final Risk")
            st.markdown(get_risk_badge_html(final_risk_level), unsafe_allow_html=True)

        left, right = st.columns(2)
        with left:
            with st.container(border=True):
                st.markdown("### Patient Information")
                st.write(f"**Patient ID:** {patient_info.get('patient_id', '')}")
                st.write(f"**Patient Name:** {patient_info.get('patient_name', '')}")
                st.write(f"**Age:** {patient_info.get('age', '')}")
                st.write(f"**Sex:** {patient_info.get('sex', '')}")

        with right:
            with st.container(border=True):
                st.markdown("### Priority")
                st.write(f"**Priority Level:** {priority_level}")
                st.write(get_result_text(risk_result, "assessment_summary", default="Assessment completed successfully."))

        with st.container(border=True):
            st.markdown("### Alerts")
            alerts = risk_result.get("alerts", [])
            if alerts:
                for line in alerts:
                    st.markdown(f"- {line}")
            else:
                st.info("No major alert messages generated.")

        with st.container(border=True):
            st.markdown("### Recommendation Summary")
            st.write(get_result_text(recommendation_result, "recommendation_summary", default="No recommendation summary available."))

        with st.expander("Debug Result Values"):
            st.write("Fusion Result:", fusion_result)
            st.write("Risk Result:", risk_result)

elif page == "Explainability & Recommendations":
    st.subheader("Explainability and Recommendations")

    if st.session_state.fusion_result is None:
        st.info("Run a patient assessment first or load one from Recent Records.")
    else:
        shap_result = st.session_state.shap_result or {}
        lime_result = st.session_state.lime_result or {}
        anchor_result = st.session_state.anchor_result or {}
        recommendation_result = st.session_state.recommendation_result or {}
        risk_result = st.session_state.risk_result or {}

        tab1, tab2, tab3, tab4 = st.tabs(
            ["SHAP", "LIME", "Anchor", "Recommendations"]
        )

        with tab1:
            c1, c2 = st.columns(2)
            with c1:
                with st.container(border=True):
                    st.markdown("### Clinical SHAP Summary")
                    st.write(get_result_text(shap_result, "clinical_shap_summary", default="Not available"))
                    for item in shap_result.get("clinical_shap_top_features", []):
                        st.markdown(f"- {item.get('display_name', item.get('feature', ''))}")
            with c2:
                with st.container(border=True):
                    st.markdown("### Lifestyle SHAP Summary")
                    st.write(get_result_text(shap_result, "lifestyle_shap_summary", default="Not available"))
                    for item in shap_result.get("lifestyle_shap_top_features", []):
                        st.markdown(f"- {item.get('display_name', item.get('feature', ''))}")

        with tab2:
            c1, c2 = st.columns(2)
            with c1:
                with st.container(border=True):
                    st.markdown("### Clinical LIME Summary")
                    st.write(get_result_text(lime_result, "clinical_lime_summary", default="Not available"))
                    for item in lime_result.get("clinical_lime_top_rules", []):
                        st.markdown(f"- {item.get('display_rule', item.get('rule', ''))}")
            with c2:
                with st.container(border=True):
                    st.markdown("### Lifestyle LIME Summary")
                    st.write(get_result_text(lime_result, "lifestyle_lime_summary", default="Not available"))
                    for item in lime_result.get("lifestyle_lime_top_rules", []):
                        st.markdown(f"- {item.get('display_rule', item.get('rule', ''))}")

        with tab3:
            c1, c2 = st.columns(2)
            with c1:
                with st.container(border=True):
                    st.markdown("### Clinical Anchor Summary")
                    st.write(get_result_text(anchor_result, "clinical_anchor_summary", default="Not available"))
                    for item in anchor_result.get("clinical_anchor_rules", []):
                        st.markdown(f"- {item.get('display_rule', item.get('rule', ''))}")
            with c2:
                with st.container(border=True):
                    st.markdown("### Lifestyle Anchor Summary")
                    st.write(get_result_text(anchor_result, "lifestyle_anchor_summary", default="Not available"))
                    for item in anchor_result.get("lifestyle_anchor_rules", []):
                        st.markdown(f"- {item.get('display_rule', item.get('rule', ''))}")

        with tab4:
            with st.container(border=True):
                st.markdown("### Recommendation Summary")
                st.write(get_result_text(recommendation_result, "recommendation_summary", default="Not available"))

            with st.container(border=True):
                st.markdown("### Top Recommendations")
                recs = recommendation_result.get("recommendations", [])
                if recs:
                    for line in recs[:6]:
                        st.markdown(f"- {line}")
                else:
                    st.info("No recommendation lines available.")

            with st.expander("Show All Recommendations"):
                recs = recommendation_result.get("recommendations", [])
                if recs:
                    for line in recs:
                        st.markdown(f"- {line}")

            with st.container(border=True):
                st.markdown("### Key Tags")
                tags = [
                    get_result_text(risk_result, "final_risk_level", default="Low"),
                    get_result_text(risk_result, "priority_level", default="Routine"),
                    "Hybrid fusion",
                    "Patient-specific XAI",
                ]
                show_tags(tags)

elif page == "Recent Records":
    st.subheader("Recent Patient Assessments")
    records_df = get_recent_assessments(limit=50)

    if records_df.empty:
        with st.container(border=True):
            st.info("No assessment records available yet.")
    else:
        with st.container(border=True):
            st.markdown("### Stored Records")
            st.dataframe(records_df.drop(columns=["id"]), use_container_width=True, hide_index=True)

        with st.container(border=True):
            st.markdown("### View or Load Record Details")
            view_options = [
                f"{row['id']} | {row['patient_id']} | {row['patient_name']} | {row['assessment_time']}"
                for _, row in records_df.iterrows()
            ]

            selected_view = st.selectbox("Select a record", view_options)

            if selected_view:
                selected_id = int(selected_view.split("|")[0].strip())
                detail_df = get_assessment_by_id(selected_id)

                if not detail_df.empty:
                    row = detail_df.iloc[0]

                    left, right = st.columns(2)
                    with left:
                        with st.container(border=True):
                            st.markdown("### Patient Details")
                            st.write(f"**Record ID:** {row['id']}")
                            st.write(f"**Patient ID:** {row['patient_id']}")
                            st.write(f"**Patient Name:** {row['patient_name']}")
                            st.write(f"**Age:** {row['age']}")
                            st.write(f"**Sex:** {row['sex']}")
                            st.write(f"**Created At:** {row['created_at']}")

                    with right:
                        with st.container(border=True):
                            fusion = safe_json_loads(row["fusion_json"])
                            risk = safe_json_loads(row["risk_json"])
                            st.markdown("### Final Result")
                            st.write(f"**Final Risk:** {get_result_text(risk, 'final_risk_level', default=get_result_text(fusion, 'final_stage', default=''))}")
                            st.write(f"**Priority Level:** {get_result_text(risk, 'priority_level', default='')}")
                            st.write(f"**Clinical Probability:** {format_probability(row['clinical_probability'])}")
                            st.write(f"**Lifestyle Probability:** {format_probability(row['lifestyle_probability'])}")
                            st.write(f"**Final Probability:** {format_probability(row['final_probability'])}")

                    if st.button("Load This Record Into Current Session", use_container_width=True):
                        load_record_into_session(row)
                        st.success("Record loaded into current session. Open Assessment Summary or Explainability & Recommendations.")

        with st.container(border=True):
            st.markdown("### Delete Records")
            delete_options = [
                f"{row['id']} | {row['patient_id']} | {row['patient_name']} | {row['assessment_time']}"
                for _, row in records_df.iterrows()
            ]

            selected_options = st.multiselect("Select records to delete", delete_options)

            if selected_options:
                selected_ids = [int(option.split("|")[0].strip()) for option in selected_options]
                st.warning("Selected records will be permanently deleted from the local database.")

                if st.button("Delete Selected Records", use_container_width=True):
                    delete_assessments_by_ids(selected_ids)
                    st.success("Selected records deleted successfully.")