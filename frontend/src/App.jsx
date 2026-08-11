import { useState } from "react";
import PatientForm from "./pages/PatientForm";
import ResultDashboard from "./pages/ResultDashboard";

const API_BASE_URL = "http://127.0.0.1:8000";

export default function App() {
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [showDashboard, setShowDashboard] = useState(false);
  const [formSeed, setFormSeed] = useState(0);
  const [initialFormData, setInitialFormData] = useState(null);

  const normalizeResponse = (data) => {
    return {
      patient_name: data?.patient_name || "Patient",
      clinical_input: data?.clinical_input || {},
      lifestyle_input: data?.lifestyle_input || {},
      fusion_result: {
        Clinical_Risk_Normalized:
          Number(data?.fusion_result?.Clinical_Risk_Normalized ?? 0),
        Lifestyle_Risk_Normalized:
          Number(data?.fusion_result?.Lifestyle_Risk_Normalized ?? 0),
        Base_Fusion_Risk_Percent:
          Number(data?.fusion_result?.Base_Fusion_Risk_Percent ?? 0),
        Critical_Boost_Percent:
          Number(data?.fusion_result?.Critical_Boost_Percent ?? 0),
        Final_Fusion_Risk_Percent:
          Number(data?.fusion_result?.Final_Fusion_Risk_Percent ?? 0),
        Risk_Level: data?.fusion_result?.Risk_Level || "Low",
        Priority_Level: data?.fusion_result?.Priority_Level || "Low",
        Override_Reasons: Array.isArray(data?.fusion_result?.Override_Reasons)
          ? data.fusion_result.Override_Reasons
          : [],
        Explanation_Summary: data?.fusion_result?.Explanation_Summary || ""
      },
      factor_insights: Array.isArray(data?.factor_insights)
        ? data.factor_insights
        : [],
      shap_result: {
        image_base64: data?.shap_result?.image_base64 || null,
        summary: data?.shap_result?.summary || "",
        top_features: Array.isArray(data?.shap_result?.top_features)
          ? data.shap_result.top_features
          : []
      },
      lime_result: {
        summary: data?.lime_result?.summary || "",
        features: Array.isArray(data?.lime_result?.features)
          ? data.lime_result.features
          : []
      },
      anchor_result: {
        summary: data?.anchor_result?.summary || "",
        rules: Array.isArray(data?.anchor_result?.rules)
          ? data.anchor_result.rules
          : [],
        precision:
          data?.anchor_result?.precision !== undefined
            ? data.anchor_result.precision
            : null,
        coverage:
          data?.anchor_result?.coverage !== undefined
            ? data.anchor_result.coverage
            : null
      },
      counterfactual_result: {
        final_risk_level:
          data?.counterfactual_result?.final_risk_level ||
          data?.fusion_result?.Risk_Level ||
          "Low",
        modifiable_factor_count:
          Number(data?.counterfactual_result?.modifiable_factor_count ?? 0),
        top_priority_actions: Array.isArray(
          data?.counterfactual_result?.top_priority_actions
        )
          ? data.counterfactual_result.top_priority_actions
          : [],
        counterfactual_summary:
          data?.counterfactual_result?.counterfactual_summary || ""
      }
    };
  };

  const handleSubmit = async (payload) => {
    setLoading(true);
    setError("");
    setResult(null);

    try {
      const response = await fetch(`${API_BASE_URL}/api/predict`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify(payload)
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data?.detail || "Prediction failed");
      }

      const normalized = normalizeResponse({
        ...data,
        clinical_input: payload?.clinical_input || {},
        lifestyle_input: payload?.lifestyle_input || {}
      });

      const history = JSON.parse(localStorage.getItem("patients") || "[]");
      history.unshift({
        timestamp: new Date().toISOString(),
        patient_name: normalized.patient_name,
        input: payload,
        result: normalized
      });
      localStorage.setItem("patients", JSON.stringify(history.slice(0, 10)));

      setInitialFormData({
        patient_name: normalized.patient_name,
        clinical_input: payload?.clinical_input || {},
        lifestyle_input: payload?.lifestyle_input || {}
      });
      setResult(normalized);
      setShowDashboard(true);
    } catch (err) {
      setError(
        err.message || "Something went wrong while running the analysis."
      );
      setShowDashboard(false);
    } finally {
      setLoading(false);
    }
  };

  const handleBackToInput = () => {
    setShowDashboard(false);
    setError("");
  };

  const handleLoadRecord = (loadedRecord) => {
    if (!loadedRecord) return;

    const normalizedLoaded = normalizeResponse({
      patient_name: loadedRecord?.patient_name || "Patient",
      clinical_input: loadedRecord?.clinical_input || {},
      lifestyle_input: loadedRecord?.lifestyle_input || {},
      fusion_result: loadedRecord?.fusion_result || {},
      factor_insights: loadedRecord?.factor_insights || [],
      shap_result: loadedRecord?.shap_result || {},
      lime_result: loadedRecord?.lime_result || {},
      anchor_result: loadedRecord?.anchor_result || {},
      counterfactual_result: loadedRecord?.counterfactual_result || {}
    });

    setInitialFormData({
      patient_name: normalizedLoaded.patient_name,
      clinical_input: normalizedLoaded.clinical_input || {},
      lifestyle_input: normalizedLoaded.lifestyle_input || {}
    });

    setResult(normalizedLoaded);
    setError("");
    setShowDashboard(true);
    setFormSeed((prev) => prev + 1);
  };

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div>
          <div className="brand-row">
            <div className="brand-box">CV</div>
            <div>
              <h1>CardioRisk AI</h1>
              <p>Multimodal Clinical Decision Dashboard</p>
            </div>
          </div>
        </div>

        <div className="sidebar-footer">
          <div>Smart Early Cardiovascular Risk Detection</div>
          <div>Multimodal Data + Explainable AI</div>
          <div>FastAPI + React</div>
        </div>
      </aside>

      <main className="main-panel">
        {!showDashboard && (
          <>
            <header className="page-header">
              <h2>Cardiovascular Risk Assessment</h2>
              <p>
                Enter patient clinical and lifestyle information to generate
                multimodal risk estimation, explanation summary, and priority
                actions.
              </p>
            </header>

            <PatientForm
              key={formSeed}
              onSubmit={handleSubmit}
              loading={loading}
              initialData={initialFormData}
            />

            {error && (
              <section className="card error-card" style={{ marginTop: "24px" }}>
                <h3>System Error</h3>
                <pre>{error}</pre>
              </section>
            )}
          </>
        )}

        {showDashboard && result && (
          <div className="fade-in">
            <ResultDashboard
              result={result}
              onBack={handleBackToInput}
              onLoadRecord={handleLoadRecord}
            />
          </div>
        )}
      </main>
    </div>
  );
}