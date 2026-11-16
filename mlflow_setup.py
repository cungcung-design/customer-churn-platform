import mlflow
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
TRACKING_DB = PROJECT_DIR / "mlflow.db"
TRACKING_URI = f"sqlite:///{TRACKING_DB.as_posix()}"

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment("customer-churn-prediction")

print("MLflow Tracking URI:", mlflow.get_tracking_uri())
print("Experiment:", "customer-churn-prediction")
