"""
=============================================================================
  Diabetes Prediction API — FastAPI Backend
  Serves POST /predict using the trained sklearn Pipeline (model.pkl).
  Includes CORS middleware for cross-origin React frontend requests.
=============================================================================
"""

import os
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ── App Initialization ───────────────────────────────────────────────────────
app = FastAPI(
    title="Diabetes Prediction API",
    description="Predicts diabetes risk using a trained RandomForest pipeline.",
    version="1.0.0",
)

# ── CORS Middleware — allows the React frontend to call this API ─────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],                # In production, restrict to your domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Load the trained pipeline at startup ─────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")

try:
    pipeline = joblib.load(MODEL_PATH)
    print(f"✅  Model loaded from {MODEL_PATH}")
except FileNotFoundError:
    pipeline = None
    print(
        "⚠️  model.pkl not found! Run `python train_model.py` first.\n"
        f"   Expected path: {MODEL_PATH}"
    )


# ── Pydantic Request Schema ─────────────────────────────────────────────────
class PatientData(BaseModel):
    """
    Schema for the 8 medical features from the PIMA Indians dataset.
    Each field has validation constraints and descriptive metadata.
    """

    pregnancies: int = Field(
        ..., ge=0, le=20, description="Number of pregnancies"
    )
    glucose: float = Field(
        ..., gt=0, le=300, description="Plasma glucose concentration (mg/dL)"
    )
    blood_pressure: float = Field(
        ..., gt=0, le=200, description="Diastolic blood pressure (mm Hg)"
    )
    skin_thickness: float = Field(
        ..., gt=0, le=100, description="Triceps skin fold thickness (mm)"
    )
    insulin: float = Field(
        ..., gt=0, le=900, description="2-Hour serum insulin (mu U/ml)"
    )
    bmi: float = Field(
        ..., gt=0, le=70, description="Body mass index (kg/m²)"
    )
    diabetes_pedigree: float = Field(
        ..., gt=0, le=3.0, description="Diabetes pedigree function"
    )
    age: int = Field(
        ..., ge=1, le=120, description="Age in years"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "pregnancies": 2,
                "glucose": 120.0,
                "blood_pressure": 70.0,
                "skin_thickness": 30.0,
                "insulin": 80.0,
                "bmi": 25.5,
                "diabetes_pedigree": 0.5,
                "age": 33,
            }
        }


# ── Pydantic Response Schema ────────────────────────────────────────────────
class PredictionResponse(BaseModel):
    """Structured response containing prediction label and confidence."""

    prediction: int              # 0 = Healthy, 1 = At Risk
    label: str                   # "Healthy" or "At Risk"
    confidence: float            # Probability percentage (0-100)
    risk_factors: list[str]      # Flagged abnormal values


# ── Helper: Identify Risk Factors ────────────────────────────────────────────
def identify_risk_factors(data: PatientData) -> list[str]:
    """
    Compare patient values against clinical thresholds and
    return a list of concerning metrics for the dashboard.
    """
    risks = []
    if data.glucose > 140:
        risks.append("High glucose level")
    if data.blood_pressure > 90:
        risks.append("Elevated blood pressure")
    if data.bmi > 30:
        risks.append("Obesity (BMI > 30)")
    if data.age > 45:
        risks.append("Age above 45")
    if data.insulin > 200:
        risks.append("Elevated insulin level")
    if data.diabetes_pedigree > 1.0:
        risks.append("Strong family history")
    if data.pregnancies > 5:
        risks.append("Multiple pregnancies")
    return risks


# ── Prediction Endpoint ─────────────────────────────────────────────────────
@app.post("/predict", response_model=PredictionResponse)
async def predict_diabetes(data: PatientData):
    """
    Accepts 8 medical features, runs them through the trained
    sklearn pipeline, and returns a prediction with confidence.
    """
    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run `python train_model.py` to generate model.pkl.",
        )

    # Build feature array in the exact column order the model expects
    features = np.array(
        [
            [
                data.pregnancies,
                data.glucose,
                data.blood_pressure,
                data.skin_thickness,
                data.insulin,
                data.bmi,
                data.diabetes_pedigree,
                data.age,
            ]
        ]
    )

    # Predict class and probability
    prediction = int(pipeline.predict(features)[0])
    probabilities = pipeline.predict_proba(features)[0]

    # Map binary output to human-readable label
    label = "At Risk" if prediction == 1 else "Healthy"

    # Confidence = probability of the predicted class, as a percentage
    confidence = round(float(probabilities[prediction]) * 100, 2)

    # Identify clinical risk factors
    risk_factors = identify_risk_factors(data)

    return PredictionResponse(
        prediction=prediction,
        label=label,
        confidence=confidence,
        risk_factors=risk_factors,
    )


# ── Health Check ─────────────────────────────────────────────────────────────
@app.get("/health")
async def health_check():
    """Quick liveness probe for deployment readiness."""
    return {
        "status": "healthy",
        "model_loaded": pipeline is not None,
    }
