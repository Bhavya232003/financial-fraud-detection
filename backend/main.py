"""
main.py — FastAPI application for the Financial Fraud Detection System.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

_BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(_BACKEND_DIR, "fraud_model.joblib")
PREPROCESSOR_PATH = os.path.join(_BACKEND_DIR, "fraud_preprocessor.joblib")

app = FastAPI(title="Financial Fraud Detection API", version="3.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None
preprocessor = None


@app.on_event("startup")
def load_artifacts():
    global model, preprocessor
    for path, label in [(MODEL_PATH, "Model"), (PREPROCESSOR_PATH, "Preprocessor")]:
        if not os.path.exists(path):
            raise RuntimeError(f"{label} not found at '{path}'. Run 'python backend/model.py' first.")
    model = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    print("[DONE] Model and preprocessor loaded.")


class TransactionInput(BaseModel):
    Amount: float = Field(..., gt=0, description="Transaction amount in USD.")
    Transaction_Type: str = Field(..., description="PAYMENT | TRANSFER | CASH_OUT | DEBIT | CASH_IN")
    Location: str = Field(..., description="City of transaction.")
    Device_Type: str = Field(..., description="Mobile | Laptop | Tablet | Desktop")
    Old_Balance_Orig: float = Field(0.0, description="Sender balance before transaction.")
    New_Balance_Orig: float = Field(0.0, description="Sender balance after transaction.")
    Old_Balance_Dest: float = Field(0.0, description="Recipient balance before transaction.")
    New_Balance_Dest: float = Field(0.0, description="Recipient balance after transaction.")
    Timestamp: str = Field("2024-01-01T12:00:00", description="ISO 8601 datetime.")

    model_config = {
        "json_schema_extra": {
            "example": {
                "Amount": 1250.75,
                "Transaction_Type": "TRANSFER",
                "Location": "London",
                "Device_Type": "Mobile",
                "Old_Balance_Orig": 1250.75,
                "New_Balance_Orig": 0.0,
                "Old_Balance_Dest": 500.0,
                "New_Balance_Dest": 1750.75,
                "Timestamp": "2024-05-15T02:30:00",
            }
        }
    }


class PredictionOutput(BaseModel):
    prediction: str
    confidence_score: float
    fraud_probability: float
    risk_level: str
    threshold_used: float


@app.get("/", summary="Health check")
def root():
    return {"status": "ok", "message": "Fraud Detection API is running"}


@app.post("/predict", response_model=PredictionOutput, summary="Predict transaction fraud")
def predict(
    transaction: TransactionInput,
    threshold: float = Query(default=0.3, ge=0.1, le=0.9),
):
    try:
        features = preprocessor.transform(transaction.model_dump())
        proba = model.predict_proba(features)[0]
        fraud_prob = float(proba[1])
        is_fraud = fraud_prob > threshold
        confidence = round(float(proba[1 if is_fraud else 0]), 4)

        if fraud_prob < 0.3:
            risk_level = "Low"
        elif fraud_prob <= 0.6:
            risk_level = "Medium"
        else:
            risk_level = "High"

        return PredictionOutput(
            prediction="Fraud" if is_fraud else "Not Fraud",
            confidence_score=confidence,
            fraud_probability=round(fraud_prob, 4),
            risk_level=risk_level,
            threshold_used=round(threshold, 2),
        )
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Prediction failed: {str(exc)}") from exc
