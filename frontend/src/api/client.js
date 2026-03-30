const API_BASE_URL = "http://127.0.0.1:8000/api";

export async function predictCase(payload) {
  const response = await fetch(`${API_BASE_URL}/predict`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(payload),
  });

  if (!response.ok) {
    const errorText = await response.text();
    throw new Error(errorText || "Prediction request failed.");
  }

  return response.json();
}

export async function getPredictionRecords() {
  try {
    const response = await fetch(`${API_BASE_URL}/records`);

    if (!response.ok) {
      return [];
    }

    return response.json();
  } catch (error) {
    return [];
  }
}