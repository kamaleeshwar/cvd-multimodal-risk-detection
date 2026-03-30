export const predictPatient = async (data) => {
  const res = await fetch("http://127.0.0.1:8000/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });
  return res.json();
};