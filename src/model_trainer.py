import mlflow
import mlflow.sklearn
import pickle
import numpy as np
import argparse
import os
import logging
import matplotlib.pyplot as plt
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from dotenv import load_dotenv
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, 
    precision_recall_fscore_support, 
    confusion_matrix, 
    ConfusionMatrixDisplay,
    classification_report # Added requirement
)
from src.data_processor import load_and_preprocess_data

# Standardized logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

load_dotenv()

def parse_args():
    parser = argparse.ArgumentParser(description="MLflow Training Pipeline")
    parser.add_argument("--dataset_name", type=str, default="breast_cancer", help="Dataset: breast_cancer, iris, or wine")
    parser.add_argument("--c_value", type=float, default=1.0, help="Inverse regularization strength")
    return parser.parse_args()

def compute_metrics(y_true, y_pred):
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted")
    acc = accuracy_score(y_true, y_pred)
    return {"accuracy": acc, "precision": precision, "recall": recall, "f1_score": f1}

# MLflow Config
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
EXPERIMENT_NAME = "Classification_Workflows"
mlflow.set_experiment(EXPERIMENT_NAME)
client = MlflowClient()

def train_model(dataset_name: str, C: float = 1.0, penalty: str = 'l2', random_state: int = 42):
    plot_filename = "confusion_matrix.png"
    scaler_path = "scaler.pkl"
    report_filename = "classification_report.txt" # Added requirement
    
    try:
        # 1. Data Loading
        X_train, X_test, y_train, y_test, scaler = load_and_preprocess_data(dataset_name)
        with open(scaler_path, "wb") as f:
            pickle.dump(scaler, f)

        model_params = {
            "solver": "lbfgs",
            "max_iter": 1000,
            "random_state": random_state,
            "C": C,
            "penalty": penalty
        }

        # 2. MLflow Tracking
        with mlflow.start_run(run_name=f"{dataset_name}_logreg") as run:
            # 3. Training
            lr = LogisticRegression(**model_params)
            lr.fit(X_train, y_train)
            y_pred = lr.predict(X_test)
            
            # 4. Signatures & Schema
            signature = infer_signature(X_test, y_pred)

            # 5. Logging
            mlflow.log_params(model_params)
            mlflow.log_param("dataset", dataset_name)
            metrics = compute_metrics(y_test, y_pred)
            mlflow.log_metrics(metrics)

            # Log Model & Register immediately
            mlflow.sklearn.log_model(
                sk_model=lr,
                artifact_path="model",
                signature=signature,
                input_example=X_test[:3],
                registered_model_name="ClassificationModel"
            )

            # 6. Artifact Generation (Plots)
            cm = confusion_matrix(y_test, y_pred)
            fig, ax = plt.subplots(figsize=(8, 6))
            disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=lr.classes_)
            disp.plot(cmap=plt.cm.Blues, ax=ax)
            plt.title(f"Confusion Matrix - {dataset_name}")
            plt.savefig(plot_filename)
            plt.close(fig)

            # 6.1 Artifact Generation (Classification Report) - Added requirement
            report = classification_report(y_test, y_pred)
            with open(report_filename, "w") as f:
                f.write(report)

            mlflow.log_artifact(plot_filename, artifact_path="evaluation")
            mlflow.log_artifact(report_filename, artifact_path="evaluation") # Added requirement
            mlflow.log_artifact(scaler_path, artifact_path="preprocessing_artifacts")
            
            logger.info(f"Run completed. ID: {run.info.run_id}")
            current_run_id = run.info.run_id

        # 7. Model Registry Promotion Logic
        runs = mlflow.search_runs(
            experiment_names=[EXPERIMENT_NAME],
            filter_string=f"params.dataset = '{dataset_name}'",
            order_by=["metrics.accuracy DESC"],
            max_results=1
        )

        if runs.empty:
            logger.warning("No runs found for dataset — skipping promotion")
            return

        best_run_id = runs.iloc[0].run_id
        best_accuracy = runs.iloc[0]["metrics.accuracy"]

        logger.info(f"Best run from MLflow search → {best_run_id} (accuracy={best_accuracy})")

        # Find model version linked to that run
        model_versions = client.search_model_versions("name='ClassificationModel'")

        best_version = None
        for mv in model_versions:
            if mv.run_id == best_run_id:
                best_version = mv.version
                break

        if best_version is None:
            logger.warning(
                "Best run does not have a registered model version yet → skipping promotion"
            )
            return

        # Promote ONLY the true best version
        client.transition_model_version_stage(
            name="ClassificationModel",
            version=best_version,
            stage="Production",
            archive_existing_versions=True
        )

        # 8. Add Required Metadata - Added requirement
        client.update_registered_model(
            name="ClassificationModel",
            description="Production-grade Logistic Regression model tracked via MLflow."
        )
        client.set_registered_model_tag(name="ClassificationModel", key="task", value="classification")

        logger.info(f"Promoted version {best_version} to Production with tags and description.")

    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        raise
    finally:
        # Cleanup local storage (added report to cleanup list)
        for temp_file in [plot_filename, scaler_path, report_filename]:
            if os.path.exists(temp_file):
                os.remove(temp_file)

if __name__ == "__main__":
    args = parse_args()
    # Execute a run
    train_model(dataset_name=args.dataset_name, C=args.c_value)