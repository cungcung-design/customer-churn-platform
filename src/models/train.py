
import os
import json
import pandas as pd
import joblib

os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"

import mlflow
import mlflow.sklearn

from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

from xgboost import XGBClassifier


DATA_PATH = Path("data/processed")
MODEL_PATH = Path("models")
TRACKING_PATH = Path("mlruns")

MODEL_PATH.mkdir(parents=True, exist_ok=True)

THRESHOLD_PATH = MODEL_PATH / "model_threshold.json"


def setup_mlflow():

    tracking_uri = TRACKING_PATH.resolve().as_uri()

    mlflow.set_tracking_uri(tracking_uri)

    mlflow.set_experiment("customer-churn-prediction")

    print("MLflow tracking URI:", tracking_uri)


def load_data():

    X_train = pd.read_csv(
        DATA_PATH / "X_train_processed.csv",
        encoding="utf-8-sig"
    )

    X_test = pd.read_csv(
        DATA_PATH / "X_test_processed.csv",
        encoding="utf-8-sig"
    )

    y_train = pd.read_csv(
        DATA_PATH / "y_train.csv",
        encoding="utf-8-sig"
    ).squeeze("columns")

    y_test = pd.read_csv(
        DATA_PATH / "y_test.csv",
        encoding="utf-8-sig"
    ).squeeze("columns")

    return X_train, X_test, y_train, y_test


def load_threshold():

    if THRESHOLD_PATH.exists():

        with open(THRESHOLD_PATH, "r") as file:
            threshold_data = json.load(file)

        return float(threshold_data["threshold"])

    return 0.5


def build_models():

    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1
        ),

        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1
        )
    }


def compare_models(X_train, y_train):

    models = build_models()

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    results = []

    print("\n--- CROSS-VALIDATION RESULTS ---")

    for name, model in models.items():

        with mlflow.start_run(run_name=name):

            mlflow.log_param("model_name", name)
            mlflow.log_params(model.get_params())

            scores = cross_val_score(
                model,
                X_train,
                y_train,
                cv=cv,
                scoring="roc_auc",
                n_jobs=1
            )

            mean_score = scores.mean()
            std_score = scores.std()

            mlflow.log_metric("cv_roc_auc_mean", mean_score)
            mlflow.log_metric("cv_roc_auc_std", std_score)

            results.append({
                "model": name,
                "mean_roc_auc": mean_score,
                "std_roc_auc": std_score
            })

            print(
                f"{name}: "
                f"ROC-AUC = {mean_score:.4f} "
                f"(+/- {std_score:.4f})"
            )

    results_df = pd.DataFrame(results)

    best_name = results_df.loc[
        results_df["mean_roc_auc"].idxmax(),
        "model"
    ]

    print("\nBest model from cross-validation:", best_name)

    return models[best_name], best_name, results_df


def evaluate_model(
    model,
    best_name,
    X_train,
    y_train,
    X_test,
    y_test,
    threshold
):

    with mlflow.start_run(run_name=f"{best_name}-final"):

        model.fit(X_train, y_train)

        probabilities = model.predict_proba(X_test)[:, 1]

        predictions = (
            probabilities >= threshold
        ).astype(int)

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(
            y_test, predictions, zero_division=0
        )
        recall = recall_score(
            y_test, predictions, zero_division=0
        )
        f1 = f1_score(
            y_test, predictions, zero_division=0
        )
        f2 = fbeta_score(
            y_test, predictions, beta=2, zero_division=0
        )
        roc_auc = roc_auc_score(y_test, probabilities)

        mlflow.log_param("selected_model", best_name)
        mlflow.log_param("decision_threshold", threshold)

        mlflow.log_metric("test_accuracy", accuracy)
        mlflow.log_metric("test_precision", precision)
        mlflow.log_metric("test_recall", recall)
        mlflow.log_metric("test_f1", f1)
        mlflow.log_metric("test_f2", f2)
        mlflow.log_metric("test_roc_auc", roc_auc)

        mlflow.sklearn.log_model(
            model,
            name="model"
        )

        print("\n--- FINAL TEST SET EVALUATION ---")
        print("Threshold:", threshold)
        print("Accuracy:", round(accuracy, 4))
        print("Precision:", round(precision, 4))
        print("Recall:", round(recall, 4))
        print("F1-score:", round(f1, 4))
        print("F2-score:", round(f2, 4))
        print("ROC-AUC:", round(roc_auc, 4))

        print("\n--- CLASSIFICATION REPORT ---")
        print(classification_report(y_test, predictions))

        matrix = confusion_matrix(y_test, predictions)

        print("\n--- CONFUSION MATRIX ---")
        print(matrix)

        mlflow.log_dict(
            {
                "confusion_matrix": matrix.tolist(),
                "labels": ["Not Churn", "Churn"]
            },
            "evaluation/confusion_matrix.json"
        )

    return model


def main():

    setup_mlflow()

    X_train, X_test, y_train, y_test = load_data()

    threshold = load_threshold()

    print("\nTraining data:", X_train.shape)
    print("Testing data:", X_test.shape)
    print("Decision threshold:", threshold)

    best_model, best_name, results = compare_models(
        X_train,
        y_train
    )

    trained_model = evaluate_model(
        best_model,
        best_name,
        X_train,
        y_train,
        X_test,
        y_test,
        threshold
    )

    joblib.dump(
        trained_model,
        MODEL_PATH / "best_model.joblib"
    )

    results.to_csv(
        DATA_PATH / "model_comparison.csv",
        index=False,
        encoding="utf-8"
    )

    print("\nSelected model:", best_name)
    print("Model saved successfully.")
    print("MLflow experiment tracking completed!")


if __name__ == "__main__":
    main()
