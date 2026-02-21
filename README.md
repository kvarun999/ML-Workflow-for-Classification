# MLOps Classification Workflow: Training to Deployment

A production-ready machine learning workflow focused on reproducibility, experiment tracking, and model deployment. This project trains a classification model on the Breast Cancer dataset, tracks experiments using MLflow, and serves the best model via a containerized FastAPI service.

## 🏗️ High-Level Architecture

1. **Model Training (`src/model_trainer.py`)**: A Python script that loads data, trains a Logistic Regression model, and logs hyperparameters, metrics, and artifacts (confusion matrix, scaler, classification report) to MLflow.
2. **MLflow Tracking Server**: Orchestrated via Docker Compose, it acts as the central registry and source of truth for the model's lifecycle, utilizing SQLite for metadata and local volume mapping for artifacts.
3. **Inference API (`src/inference_api.py`)**: A stateless FastAPI microservice that loads the "Production" tagged model from the MLflow registry at startup (Singleton pattern) and exposes a `/predict` endpoint.
4. **Docker Compose**: Bridges the MLflow Tracking Server and the Inference API into an isolated, reproducible network environment.

## ⚙️ Prerequisites

- **Docker & Docker Compose**: Must be installed and running.
- **Python 3.9+**: For local training execution.
- **Conda/Virtual Environment**: Install dependencies using `pip install -r requirements.txt`.

## 🚀 Setup & Execution

### 1. Start the Infrastructure

Bring up the MLflow Tracking Server and the Inference API using Docker Compose:

```bash
docker-compose up --build -d
Note: The API will initially report 503 Service Unavailable on the /health endpoint until a model is trained and registered.

2. Run Experiments & Train the Model
Execute the training script locally to push models into the Dockerized MLflow server. You can run this multiple times with different hyperparameters to see the tracking in action.

Bash
# Default run
python -m src.model_trainer --dataset_name breast_cancer

# Run with custom regularization (C)
python -m src.model_trainer --dataset_name breast_cancer --c_value 0.5
3. Access the MLflow UI
Open your browser and navigate to:
http://localhost:5000
Here you can view the Classification_Workflows experiment, compare runs, and see the ClassificationModel registered in the Production stage.

4. Restart the API to Load the Model
Since the FastAPI app uses a lifespan hook to load the model only once at startup, you must restart it after training the first model:

Bash
docker-compose restart model_api
🧪 Testing the API
Automated Unit Tests
Run the comprehensive pytest suite inside the running API container:

Bash
docker-compose exec model_api pytest
Manual Prediction Testing
Send a POST request to the /predict endpoint with the correct number of features (30 for Breast Cancer).

Using cURL:

Bash
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{"features": [17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419, 0.07871, 1.095, 0.9053, 8.589, 153.4, 0.006399, 0.04904, 0.05373, 0.01587, 0.03003, 0.006193, 25.38, 17.33, 184.6, 2019.0, 0.1622, 0.6656, 0.7119, 0.2654, 0.4601, 0.1189]}'
Expected Response:

JSON
{
  "prediction": 0,
  "probability": [0.999, 0.001],
  "status": "ok"
}
🛠️ Design Choices & Best Practices
Singleton Pattern: The model and scaler are loaded once during the FastAPI lifespan event, preventing heavy disk I/O on every prediction request.

Stateless API: The Docker container stores no local data, fetching everything from the MLflow registry via environment variables.

Artifact Proxying: MLflow is configured with --serve-artifacts to allow seamless artifact routing between the Windows host and the Linux containers.


---
```
