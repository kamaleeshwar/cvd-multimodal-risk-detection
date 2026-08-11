import { useEffect, useMemo, useState } from "react";
import { getPredictionRecords } from "../api/client";

const tabs = ["Summary", "Explainability", "Counterfactual", "Records"];

const CLINICAL_PRIORITY_LABELS = [
  "Glucose",
  "Has Diabetes",
  "Systolic BP",
  "Diastolic BP",
  "ECG Stress Depression",
  "Chest Pain During Exercise",
  "Fasting Blood Sugar",
  "Cholesterol",
  "Heart Rate",
  "Has Angina",
  "Has Stroke",
  "Has Kidney Disease",
];

const getRiskClass = (value) => {
  const text = String(value || "").toLowerCase();
  if (text.includes("high")) return "risk-badge risk-high";
  if (text.includes("moderate")) return "risk-badge risk-moderate";
  return "risk-badge risk-low";
};

const getNormalizedRiskLevel = (value) => {
  const text = String(value || "").trim().toLowerCase();
  if (text.includes("high")) return "High";
  if (text.includes("moderate")) return "Moderate";
  if (text.includes("low")) return "Low";
  return "Unknown";
};

const formatPercent = (value) => {
  if (value === null || value === undefined || value === "") return "--";
  const num = Number(value);
  if (Number.isNaN(num)) return value;
  return `${num}%`;
};

const buildGroupedFactors = (factorInsights = []) => {
  const primary = factorInsights.filter((item) => item.level === "High");
  const secondary = factorInsights.filter((item) => item.level === "Moderate");
  const supporting = factorInsights.filter((item) => item.level === "Low");

  return {
    primary,
    secondary,
    supporting,
  };
};

const sortSecondaryFactorsForDisplay = (items = []) => {
  return [...items].sort((a, b) => {
    const aClinical = CLINICAL_PRIORITY_LABELS.includes(a.label) ? 0 : 1;
    const bClinical = CLINICAL_PRIORITY_LABELS.includes(b.label) ? 0 : 1;

    if (aClinical !== bClinical) return aClinical - bClinical;

    const aIndex = CLINICAL_PRIORITY_LABELS.indexOf(a.label);
    const bIndex = CLINICAL_PRIORITY_LABELS.indexOf(b.label);

    if (aIndex === -1 && bIndex === -1) return 0;
    if (aIndex === -1) return 1;
    if (bIndex === -1) return -1;

    return aIndex - bIndex;
  });
};

const buildReasonCards = (primaryFactors = [], secondaryFactors = [], overrideReasons = []) => {
  const primary = primaryFactors.slice(0, 2).map((item, index) => ({
    title: `Critical Reason ${index + 1}`,
    text: `${item.label} is a major contributor in this case (${item.value}).`,
    severity: "High",
  }));

  const secondary = sortSecondaryFactorsForDisplay(secondaryFactors)
    .slice(0, 2)
    .map((item, index) => ({
      title: `Key Reason ${index + 1}`,
      text: `${item.label} is a key contributing factor in this case (${item.value}).`,
      severity: "Moderate",
    }));

  const combined = [...primary, ...secondary];

  if (combined.length > 0) return combined;

  return overrideReasons.slice(0, 4).map((reason, index) => ({
    title: reason.severity === "High" ? `Critical Reason ${index + 1}` : `Key Reason ${index + 1}`,
    text:
      reason.severity === "Moderate"
        ? String(reason.text || "").replace(/secondary contributor/gi, "key contributing factor")
        : reason.text,
    severity: reason.severity,
  }));
};

const getRecordResult = (record) => {
  if (!record) return {};
  return record.result || record;
};

const getRecordFusion = (record) => {
  const result = getRecordResult(record);
  return result?.fusion_result || {};
};

const getRecordRiskLevel = (record) => {
  const fusion = getRecordFusion(record);
  return (
    fusion?.Risk_Level ||
    fusion?.risk_level ||
    record?.risk_level ||
    record?.Risk_Level ||
    "Unknown"
  );
};

const normalizeRecordForLoad = (record) => {
  const result = getRecordResult(record);

  return {
    patient_name: record?.patient_name || result?.patient_name || "Patient",
    clinical_input: record?.clinical_input || {},
    lifestyle_input: record?.lifestyle_input || {},
    fusion_result: result?.fusion_result || {},
    factor_insights: Array.isArray(result?.factor_insights) ? result.factor_insights : [],
    shap_result: result?.shap_result || {},
    lime_result: result?.lime_result || {},
    anchor_result: result?.anchor_result || {},
    counterfactual_result: result?.counterfactual_result || {},
  };
};

export default function ResultDashboard({ result, onBack, onLoadRecord }) {
  const [activeTab, setActiveTab] = useState("Summary");
  const [records, setRecords] = useState([]);
  const [recordsLoading, setRecordsLoading] = useState(false);
  const [recordsError, setRecordsError] = useState("");
  const [recordPreview, setRecordPreview] = useState(null);

  useEffect(() => {
    if (activeTab !== "Records") return;

    let cancelled = false;

    const loadRecords = async () => {
      try {
        setRecordsLoading(true);
        setRecordsError("");
        const data = await getPredictionRecords();
        if (!cancelled) {
          setRecords(Array.isArray(data) ? data : []);
        }
      } catch (error) {
        if (!cancelled) {
          setRecordsError(error?.message || "Unable to load records.");
        }
      } finally {
        if (!cancelled) {
          setRecordsLoading(false);
        }
      }
    };

    loadRecords();

    return () => {
      cancelled = true;
    };
  }, [activeTab]);

  const fusion = result?.fusion_result || {};
  const factorInsights = Array.isArray(result?.factor_insights) ? result.factor_insights : [];
  const shapResult = result?.shap_result || {};
  const limeResult = result?.lime_result || {};
  const anchorResult = result?.anchor_result || {};
  const counterfactual = result?.counterfactual_result || {};
  const patientName = result?.patient_name || "Patient";

  const groupedFactors = useMemo(() => buildGroupedFactors(factorInsights), [factorInsights]);

  const primaryFactors = groupedFactors.primary;
  const secondaryFactors = groupedFactors.secondary;
  const supportingFactors = groupedFactors.supporting;

  const criticalReasons = Array.isArray(fusion.Override_Reasons) ? fusion.Override_Reasons : [];
  const shapFeatures = Array.isArray(shapResult.top_features) ? shapResult.top_features : [];
  const limeFeatures = Array.isArray(limeResult.features) ? limeResult.features : [];
  const anchorRules = Array.isArray(anchorResult.rules) ? anchorResult.rules : [];
  const topActions = Array.isArray(counterfactual.top_priority_actions)
    ? counterfactual.top_priority_actions
    : [];

  const topReasonCards = useMemo(
    () => buildReasonCards(primaryFactors, secondaryFactors, criticalReasons),
    [primaryFactors, secondaryFactors, criticalReasons]
  );

  const displaySecondaryFactors = useMemo(
    () => sortSecondaryFactorsForDisplay(secondaryFactors).slice(0, 3),
    [secondaryFactors]
  );

  const displaySupportingFactors = useMemo(
    () => supportingFactors.slice(0, 4),
    [supportingFactors]
  );

  const displayShapText = useMemo(() => shapFeatures, [shapFeatures]);
  const displayLimeFeatures = useMemo(() => limeFeatures, [limeFeatures]);

  const riskLevel = getNormalizedRiskLevel(fusion.Risk_Level || fusion.risk_level);

  const showReasonCards =
    riskLevel === "High" || riskLevel === "Moderate" || criticalReasons.length > 0;

  const showPrimarySection = riskLevel === "High" && primaryFactors.length > 0;
  const showSecondarySection = riskLevel === "High" && displaySecondaryFactors.length > 0;
  const showModerateKeySection = riskLevel === "Moderate" && displaySecondaryFactors.length > 0;
  const showOtherEvaluatedSection = displaySupportingFactors.length > 0;

  const otherEvaluatedTitle =
    riskLevel === "Low" ? "Supporting Factors" : "Other Evaluated Factors";

  const renderMetricCard = (label, value, badgeValue = null, heavy = false) => (
    <div className={`metric-card ${heavy ? "heavy" : ""}`} key={label}>
      <span>{label}</span>
      {badgeValue ? (
        <div>
          <span className={getRiskClass(badgeValue)}>{badgeValue}</span>
        </div>
      ) : (
        <strong>{value}</strong>
      )}
    </div>
  );

  const renderFactorCard = (item, strong = false) => (
    <div className={`factor-card ${strong ? "strong-card" : ""}`} key={`${item.label}-${item.value}`}>
      <div className="factor-card-header">
        <h4>{item.label}</h4>
        <span className={getRiskClass(item.level)}>{item.level}</span>
      </div>
      <p>
        <strong>Value:</strong> {item.value}
      </p>
      <p>
        <strong>Meaning:</strong> {item.meaning}
      </p>
    </div>
  );

  const renderReasonCard = (reason, index) => (
    <div className="action-item strong-card" key={`${reason.title}-${index}`}>
      <div className="action-head">
        <h4>{reason.title}</h4>
        <span className={getRiskClass(reason.severity)}>{reason.severity}</span>
      </div>
      <p>{reason.text}</p>
    </div>
  );

  const renderSummaryPage = () => (
    <div className="result-page">
      <section className="result-hero">
        <div className="result-hero-header">
          <div>
            <p className="result-eyebrow">Clinical Decision Summary</p>
            <h1 className="result-title">Cardiovascular Risk Assessment</h1>
            <p style={{ marginTop: "10px", color: "#9eabb8", fontSize: "14px" }}>
              Patient: <strong style={{ color: "#eef3f8" }}>{patientName}</strong>
            </p>
          </div>
          <span className={getRiskClass(fusion.Risk_Level)}>{fusion.Risk_Level || "Unknown"}</span>
        </div>

        <div className="result-summary-grid">
          {renderMetricCard("Clinical Risk", formatPercent(fusion.Clinical_Risk_Normalized), null, true)}
          {renderMetricCard("Lifestyle Risk", formatPercent(fusion.Lifestyle_Risk_Normalized), null, true)}
          {renderMetricCard("Final Risk Score", formatPercent(fusion.Final_Fusion_Risk_Percent), null, true)}
          {renderMetricCard("Risk Level", null, fusion.Risk_Level, true)}
          {renderMetricCard("Priority", null, fusion.Priority_Level, true)}
        </div>
      </section>

      <section className="card fade-in">
        <h3>Assessment Summary</h3>
        <div className="doctor-box large-box">
          {fusion.Explanation_Summary || "No summary available."}
        </div>

        {showReasonCards && (
          <div className="summary-critical-list">
            {topReasonCards.length > 0 ? (
              topReasonCards.map((reason, index) => renderReasonCard(reason, index))
            ) : (
              <div className="doctor-box">No override reasons available.</div>
            )}
          </div>
        )}
      </section>

      {showPrimarySection && (
        <section className="card fade-in">
          <h3>Primary Contributors</h3>
          <div className="factor-grid">
            {primaryFactors.map((item) => renderFactorCard(item, true))}
          </div>
        </section>
      )}

      {showSecondarySection && (
        <section className="card fade-in">
          <h3>Secondary Contributors</h3>
          <div className="factor-grid">
            {displaySecondaryFactors.map((item) => renderFactorCard(item))}
          </div>
        </section>
      )}

      {showModerateKeySection && (
        <section className="card fade-in">
          <h3>Key Contributing Factors</h3>
          <div className="factor-grid">
            {displaySecondaryFactors.map((item) => renderFactorCard(item))}
          </div>
        </section>
      )}

      {showOtherEvaluatedSection && (
        <section className="card fade-in">
          <h3>{otherEvaluatedTitle}</h3>
          <div className="factor-grid">
            {displaySupportingFactors.map((item) => renderFactorCard(item))}
          </div>
        </section>
      )}
    </div>
  );

  const renderExplainabilityPage = () => {
    const maxImpact = Math.max(...shapFeatures.map((x) => Number(x.impact) || 0), 1);

    return (
      <div className="result-page">
        <section className="card xai-block fade-in">
          <h3>SHAP Explanation</h3>
          <div className="doctor-box">{shapResult.summary || "No SHAP summary available."}</div>

          <div className="shap-layout">
            <div className="shap-graph-card">
              <div className="shap-bars">
                {shapFeatures.length > 0 ? (
                  shapFeatures.map((item, index) => {
                    const width = `${((Number(item.impact) || 0) / maxImpact) * 100}%`;
                    return (
                      <div className="shap-bar-row" key={`${item.name}-${index}`}>
                        <div className="shap-bar-label">{item.name}</div>
                        <div className="shap-bar-track">
                          <div className="shap-bar-fill" style={{ width }} />
                        </div>
                        <div className="shap-bar-value">{item.impact}</div>
                      </div>
                    );
                  })
                ) : (
                  <div className="doctor-box">No SHAP features available.</div>
                )}
              </div>
            </div>

            <div className="shap-text-card">
              <div className="xai-text-list">
                {displayShapText.length > 0 ? (
                  displayShapText.map((item, index) => (
                    <div className="xai-text-item" key={`${item.name}-text-${index}`}>
                      <h4>{item.name}</h4>
                      <p>{item.impact_text}</p>
                    </div>
                  ))
                ) : (
                  <div className="doctor-box">No SHAP interpretation available.</div>
                )}
              </div>
            </div>
          </div>
        </section>

        <section className="card xai-block fade-in">
          <h3>LIME Explanation</h3>
          <div className="doctor-box">{limeResult.summary || "No LIME summary available."}</div>

          <div className="lime-grid">
            {displayLimeFeatures.length > 0 ? (
              displayLimeFeatures.map((item, index) => (
                <div className="lime-card" key={`${item.feature}-${index}`}>
                  <h4>{item.feature}</h4>
                  <p>
                    <strong>Value:</strong> {item.value}
                  </p>
                  <p>
                    <strong>Effect:</strong> {item.effect}
                  </p>
                  <p>
                    <strong>Weight:</strong> {item.weight}
                  </p>
                  <p>
                    <strong>Explanation:</strong> {item.description}
                  </p>
                </div>
              ))
            ) : (
              <div className="doctor-box">No LIME factors available.</div>
            )}
          </div>
        </section>

        <section className="card xai-block fade-in">
          <h3>Anchor Explanation</h3>
          <div className="doctor-box">{anchorResult.summary || "No Anchor summary available."}</div>

          <div className="anchor-rule-list">
            {anchorRules.length > 0 ? (
              anchorRules.map((rule, index) => (
                <div className="anchor-rule-chip" key={`${rule}-${index}`}>
                  {rule}
                </div>
              ))
            ) : (
              <div className="doctor-box">No anchor rules available.</div>
            )}
          </div>
        </section>
      </div>
    );
  };

  const renderCounterfactualPage = () => (
    <div className="result-page">
      <section className="card fade-in">
        <h3>Counterfactual Guidance</h3>
        <div className="doctor-box large-box">
          {counterfactual.counterfactual_summary || "No counterfactual guidance available."}
        </div>
      </section>

      <section className="card fade-in">
        <h3>Top Priority Actions</h3>
        <div className="action-list">
          {topActions.length > 0 ? (
            topActions.map((item, index) => (
              <div className="action-item strong-card" key={`${item.factor}-${index}`}>
                <div className="action-head">
                  <h4>{item.factor}</h4>
                  <span className={getRiskClass(item.priority)}>{item.priority}</span>
                </div>
                <p>
                  <strong>Current:</strong> {item.current_status}
                </p>
                <p>
                  <strong>Suggested change:</strong> {item.possible_change}
                </p>
                <p>
                  <strong>Reason:</strong> {item.reason}
                </p>
              </div>
            ))
          ) : (
            <div className="doctor-box">No priority actions available.</div>
          )}
        </div>
      </section>
    </div>
  );

  const renderRecordsPage = () => (
    <div className="result-page">
      <section className="card fade-in">
        <div className="records-toolbar">
          <h3>Saved Records</h3>
        </div>

        {recordsLoading && <div className="doctor-box">Loading records...</div>}
        {recordsError && <div className="doctor-box error-card">{recordsError}</div>}

        {!recordsLoading && !recordsError && records.length === 0 && (
          <div className="doctor-box">No saved records found.</div>
        )}

        {!recordsLoading && !recordsError && records.length > 0 && (
          <div className="records-grid">
            {records.map((record, index) => {
              const recordRiskLevel = getRecordRiskLevel(record);
              const normalizedRecord = normalizeRecordForLoad(record);

              return (
                <div className="record-card" key={`${record?.patient_name || "record"}-${index}`}>
                  <div className="action-head">
                    <h4>{record?.patient_name || `Patient ${index + 1}`}</h4>
                    <span className={getRiskClass(recordRiskLevel)}>
                      {recordRiskLevel}
                    </span>
                  </div>

                  <div className="record-meta">{record?.created_at || "Saved record"}</div>

                  <div className="record-actions">
                    <button
                      className="secondary-btn"
                      onClick={() =>
                        setRecordPreview({
                          record,
                          normalizedRecord,
                          index,
                        })
                      }
                    >
                      Preview
                    </button>
                    <button
                      className="primary-btn"
                      onClick={() => onLoadRecord && onLoadRecord(normalizedRecord)}
                    >
                      Load
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        )}

        {recordPreview?.record && (
          <div className="card fade-in" style={{ marginTop: "18px" }}>
            <div className="action-head">
              <h4>Record Preview</h4>
              <button className="secondary-btn" onClick={() => setRecordPreview(null)}>
                Close
              </button>
            </div>
            <div className="doctor-box">
              <pre style={{ margin: 0, whiteSpace: "pre-wrap" }}>
                {JSON.stringify(recordPreview.normalizedRecord || recordPreview.record, null, 2)}
              </pre>
            </div>
          </div>
        )}
      </section>
    </div>
  );

  return (
    <div className="result-dashboard">
      <div className="result-top-nav">
        <div className="result-step-indicator">
          {tabs.map((tab) => (
            <button
              key={tab}
              className={`step-chip ${activeTab === tab ? "active" : ""}`}
              onClick={() => setActiveTab(tab)}
              type="button"
            >
              {tab}
            </button>
          ))}
        </div>

        <div className="result-nav-actions">
          <button className="secondary-btn" onClick={onBack} type="button">
            Back to Input
          </button>
        </div>
      </div>

      {activeTab === "Summary" && renderSummaryPage()}
      {activeTab === "Explainability" && renderExplainabilityPage()}
      {activeTab === "Counterfactual" && renderCounterfactualPage()}
      {activeTab === "Records" && renderRecordsPage()}
    </div>
  );
}