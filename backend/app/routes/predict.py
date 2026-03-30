from typing import Any, Dict

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.services.predictor import predict_case
from app.routes.records import save_record

router = APIRouter()


class PredictionRequest(BaseModel):
    patient_name: str = Field(default="Patient")
    clinical_input: Dict[str, Any]
    lifestyle_input: Dict[str, Any]


@router.post("/predict")
def predict(payload: PredictionRequest):
    try:
        result = predict_case(
            clinical_input=payload.clinical_input,
            lifestyle_input=payload.lifestyle_input,
            patient_name=payload.patient_name
        )

        save_record({
            "patient_name": payload.patient_name,
            "clinical_input": payload.clinical_input,
            "lifestyle_input": payload.lifestyle_input,
            "result": result
        })

        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")