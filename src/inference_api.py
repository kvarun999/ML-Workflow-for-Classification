import mlflow.sklearn
import pickle
import os
import mlflow
import numpy as np
import logging
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, status
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
from mlflow.tracking import MlflowClient
from pydantic import BaseModel
from typing import List

# Setup Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PredictionInput(BaseModel):
    features: List[float]

load_dotenv()

# Environment-driven Configuration
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
REGISTERED_MODEL_NAME = os.getenv("REGISTERED_MODEL_NAME", "ClassificationModel")
MODEL_STAGE = os.getenv("MODEL_STAGE", "Production")
model_uri = f"models:/{REGISTERED_MODEL_NAME}/{MODEL_STAGE}"

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
client = MlflowClient()

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Singleton Pattern: Loads the model and scaler once during startup.
    This prevents expensive I/O operations on every prediction request.
    """
    try:    
        logger.info(f"Loading model from: {model_uri}")
        app.state.model = mlflow.sklearn.load_model(model_uri=model_uri)
        
        # Identify the specific run to get the associated scaler
        latest_versions = client.get_latest_versions(REGISTERED_MODEL_NAME, stages=[MODEL_STAGE])
        if not latest_versions:
            raise RuntimeError(f"No model found for {REGISTERED_MODEL_NAME} in stage {MODEL_STAGE}")

        run_id = latest_versions[0].run_id
        # Downloads to a local temp path
        scaler_artifact_path = client.download_artifacts(run_id, "preprocessing_artifacts/scaler.pkl")

        with open(scaler_artifact_path, "rb") as f:
            app.state.scaler = pickle.load(f)
        
        logger.info("Successfully loaded model and scaler artifacts.")

    except Exception as e:
        app.state.model = None
        app.state.scaler = None
        logger.error(f"❌ Critical Startup Failure: {e}", exc_info=True)
        
    yield
    # Clean up on shutdown
    app.state.model = None
    app.state.scaler = None

app = FastAPI(title="MLflow Inference API", lifespan=lifespan)

@app.get("/health")
def health_check():
    """Validates that the service is ready to handle traffic."""
    if app.state.model is None or app.state.scaler is None:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "unavailable", "detail": "Model/Scaler not loaded"}
        )
    return {"status": "ok"}

@app.post("/predict")
async def make_predictions(data: PredictionInput):
    """
    Performs inference on input features.
    Includes feature length validation and scaling.
    """
    if app.state.model is None or app.state.scaler is None:
        raise HTTPException(status_code=503, detail="Model/Scaler currently unavailable")

    # 1. Validation: Ensure feature count matches the training schema
    if len(data.features) != app.state.scaler.n_features_in_:
        raise HTTPException(
            status_code=400, 
            detail=f"Expected {app.state.scaler.n_features_in_} features, but got {len(data.features)}"
        )

    try:
        # 2. Preprocessing: Reshape and Scale
        features = np.array(data.features).reshape(1, -1)
        scaled_features = app.state.scaler.transform(features)

        # 3. Inference
        prediction = app.state.model.predict(scaled_features)
        probabilities = app.state.model.predict_proba(scaled_features)

        return {
            "prediction": int(prediction[0]),
            "probability": probabilities[0].tolist(),
            "status": "success"
        }

    except Exception as e:
        logger.error(f"Inference error: {e}")
        raise HTTPException(status_code=500, detail="Error during model inference")