from contextlib import asynccontextmanager

import json
import joblib
import pandas as pd
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal

MODEL_PATH = Path("models")
PREPROCESSOR_PATH = MODEL_PATH / "preprocessing_pipeline.joblib"
MODEL_FILE_PATH = MODEL_PATH / "best_model.joblib"
THRESHOLD_PATH = MODEL_PATH / "model_threshold.json"

model = None
preprocessor = None
threshold = 0.5


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, preprocessor, threshold

    if PREPROCESSOR_PATH.exists():
        preprocessor = joblib.load(PREPROCESSOR_PATH)
    else:
        print(f"WARNING: Preprocessor not found at {PREPROCESSOR_PATH}")

    if MODEL_FILE_PATH.exists():
        model = joblib.load(MODEL_FILE_PATH)
    else:
        print(f"WARNING: Model not found at {MODEL_FILE_PATH}")

    if THRESHOLD_PATH.exists():
        with open(THRESHOLD_PATH, "r") as f:
            threshold_data = json.load(f)
        threshold = float(threshold_data.get("threshold", 0.5))
    else:
        threshold = 0.5

    yield


app = FastAPI(title="Customer Churn Prediction API", lifespan=lifespan)


class CustomerData(BaseModel):
    SeniorCitizen: int = Field(ge=0, le=1)
    tenure: int = Field(ge=0, le=72)
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)
    gender: Literal["Male", "Female"]
    Partner: str
    Dependents: str
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str


@app.get("/")
def root():
    return {"message": "Customer Churn Prediction API"}


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "preprocessor_loaded": preprocessor is not None,
        "threshold": threshold,
    }


@app.post("/predict")
def predict_churn(customer: CustomerData):
    try:
        input_data = pd.DataFrame([customer.model_dump()])

        transformed_data = preprocessor.transform(input_data)

        if hasattr(transformed_data, "toarray"):
            transformed_data = transformed_data.toarray()

        feature_names = preprocessor.get_feature_names_out()
        transformed_df = pd.DataFrame(
            transformed_data,
            columns=feature_names,
        )

        probability = float(model.predict_proba(transformed_df)[0][1])
        prediction = int(probability >= threshold)

        return {
            "prediction": "Churn" if prediction == 1 else "No Churn",
            "churn_probability": round(probability, 4),
            "churn_percentage": round(probability * 100, 2),
            "threshold": threshold,
            "likely_to_churn": bool(prediction),
        }
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}",
        )
