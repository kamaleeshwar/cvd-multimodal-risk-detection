import { useState } from "react";

export default function PatientForm({ onSubmit, loading }) {
  const [form, setForm] = useState({
    patient_name: "Patient",
    sex: "Male",
    age: "58",
    oldpeak: "2.4",
    fbs: "1",
    exang: "1",
    chol: "290",
    trestbps: "165",
    diaBP: "102",
    BMI: "33.8",
    heartRate: "112",
    glucose: "186",
    PhysicalActivities: "No",
    SleepHours: "5",
    HadDiabetes: "Yes",
    SmokerStatus: "Current smoker - now smokes every day",
    AlcoholDrinkers: "Yes",
    HadStroke: "No",
    HadAngina: "Yes",
    HadKidneyDisease: "No"
  });

  const handleChange = (e) => {
    setForm((prev) => ({
      ...prev,
      [e.target.name]: e.target.value
    }));
  };

  const deriveClinicalSmokerValue = (smokerStatus) => {
    const value = String(smokerStatus || "").toLowerCase();
    if (value.includes("current") || value.includes("former")) {
      return 1;
    }
    return 0;
  };

  const toNum = (value) => {
    const n = Number(value);
    return Number.isNaN(n) ? 0 : n;
  };

  const handleSubmit = (e) => {
    e.preventDefault();

    const systolic = toNum(form.trestbps);
    const diastolic = toNum(form.diaBP);
    const bmi = toNum(form.BMI);
    const sleepHours = toNum(form.SleepHours);

    onSubmit({
      patient_name: form.patient_name?.trim() || "Patient",

      clinical_input: {
        sex: form.sex,
        age: toNum(form.age),
        Smkr: deriveClinicalSmokerValue(form.SmokerStatus),
        oldpeak: toNum(form.oldpeak),
        fbs: toNum(form.fbs),
        exang: toNum(form.exang),
        chol: toNum(form.chol),

        systolic_bp: systolic,
        diastolic_bp: diastolic,

        trestbps: systolic,
        diaBP: diastolic,

        BMI: bmi,
        heartRate: toNum(form.heartRate),
        glucose: toNum(form.glucose)
      },

      lifestyle_input: {
        physical_activity: form.PhysicalActivities,
        sleep_hours: sleepHours,
        has_diabetes: form.HadDiabetes,
        smoker_status: form.SmokerStatus,
        alcohol_use: form.AlcoholDrinkers,
        has_stroke: form.HadStroke,
        has_angina: form.HadAngina,
        has_kidney_disease: form.HadKidneyDisease,

        PhysicalActivities: form.PhysicalActivities,
        SleepHours: sleepHours,
        HadDiabetes: form.HadDiabetes,
        SmokerStatus: form.SmokerStatus,
        AlcoholDrinkers: form.AlcoholDrinkers,
        HadStroke: form.HadStroke,
        HadAngina: form.HadAngina,
        HadKidneyDisease: form.HadKidneyDisease,

        BMI: bmi
      }
    });
  };

  return (
    <form onSubmit={handleSubmit} className="form-grid">
      <section className="card">
        <h3>Patient Identity</h3>
        <div className="field">
          <label>Patient Name</label>
          <input
            name="patient_name"
            value={form.patient_name}
            onChange={handleChange}
            placeholder="Enter patient name"
          />
        </div>
      </section>

      <section className="card">
        <h3>Clinical Inputs</h3>

        <div className="field">
          <label>Gender</label>
          <select name="sex" value={form.sex} onChange={handleChange}>
            <option>Male</option>
            <option>Female</option>
          </select>
        </div>

        <div className="field">
          <label>Age</label>
          <input
            name="age"
            type="number"
            value={form.age}
            onChange={handleChange}
          />
        </div>

        <div className="field">
          <label>ECG Stress Depression</label>
          <input
            name="oldpeak"
            type="number"
            step="0.1"
            value={form.oldpeak}
            onChange={handleChange}
          />
        </div>

        <div className="field">
          <label>Fasting Blood Sugar</label>
          <select name="fbs" value={form.fbs} onChange={handleChange}>
            <option value="0">Normal</option>
            <option value="1">High</option>
          </select>
        </div>

        <div className="field">
          <label>Chest Pain During Exercise</label>
          <select name="exang" value={form.exang} onChange={handleChange}>
            <option value="0">No</option>
            <option value="1">Yes</option>
          </select>
        </div>

        <div className="field">
          <label>Cholesterol</label>
          <input
            name="chol"
            type="number"
            value={form.chol}
            onChange={handleChange}
          />
        </div>

        <div className="field">
          <label>Systolic BP</label>
          <input
            name="trestbps"
            type="number"
            value={form.trestbps}
            onChange={handleChange}
            placeholder="e.g. 190"
          />
        </div>

        <div className="field">
          <label>Diastolic BP</label>
          <input
            name="diaBP"
            type="number"
            value={form.diaBP}
            onChange={handleChange}
            placeholder="e.g. 140"
          />
        </div>

        <div className="field">
          <label>BMI</label>
          <input
            name="BMI"
            type="number"
            step="0.1"
            value={form.BMI}
            onChange={handleChange}
          />
        </div>

        <div className="field">
          <label>Heart Rate</label>
          <input
            name="heartRate"
            type="number"
            value={form.heartRate}
            onChange={handleChange}
          />
        </div>

        <div className="field">
          <label>Glucose</label>
          <input
            name="glucose"
            type="number"
            value={form.glucose}
            onChange={handleChange}
          />
        </div>
      </section>

      <section className="card">
        <h3>Lifestyle Inputs</h3>

        <div className="field">
          <label>Physical Activity</label>
          <select
            name="PhysicalActivities"
            value={form.PhysicalActivities}
            onChange={handleChange}
          >
            <option>Yes</option>
            <option>No</option>
          </select>
        </div>

        <div className="field">
          <label>Sleep Hours</label>
          <input
            name="SleepHours"
            type="number"
            value={form.SleepHours}
            onChange={handleChange}
          />
        </div>

        <div className="field">
          <label>Has Diabetes</label>
          <select
            name="HadDiabetes"
            value={form.HadDiabetes}
            onChange={handleChange}
          >
            <option>Yes</option>
            <option>No</option>
          </select>
        </div>

        <div className="field">
          <label>Smoker Status</label>
          <select
            name="SmokerStatus"
            value={form.SmokerStatus}
            onChange={handleChange}
          >
            <option>Never smoked</option>
            <option>Former smoker</option>
            <option>Current smoker - now smokes some days</option>
            <option>Current smoker - now smokes every day</option>
          </select>
        </div>

        <div className="field">
          <label>Alcohol Consumption</label>
          <select
            name="AlcoholDrinkers"
            value={form.AlcoholDrinkers}
            onChange={handleChange}
          >
            <option>Yes</option>
            <option>No</option>
          </select>
        </div>

        <div className="field">
          <label>Has Stroke</label>
          <select
            name="HadStroke"
            value={form.HadStroke}
            onChange={handleChange}
          >
            <option>Yes</option>
            <option>No</option>
          </select>
        </div>

        <div className="field">
          <label>Has Angina</label>
          <select
            name="HadAngina"
            value={form.HadAngina}
            onChange={handleChange}
          >
            <option>Yes</option>
            <option>No</option>
          </select>
        </div>

        <div className="field">
          <label>Has Kidney Disease</label>
          <select
            name="HadKidneyDisease"
            value={form.HadKidneyDisease}
            onChange={handleChange}
          >
            <option>Yes</option>
            <option>No</option>
          </select>
        </div>
      </section>

      <div className="form-action">
        <button type="submit" className="primary-btn" disabled={loading}>
          {loading ? "Running Analysis..." : "Run Full Analysis"}
        </button>
      </div>
    </form>
  );
}