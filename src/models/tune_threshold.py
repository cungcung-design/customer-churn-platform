
import json
import joblib
import pandas as pd

from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score
)


DATA_PATH = Path("data/processed")
MODEL_PATH = Path("models")

MODEL_PATH.mkdir(parents=True, exist_ok=True)


def load_data():

    X_train = pd.read_csv(DATA_PATH / "X_train_processed.csv")
    X_test = pd.read_csv(DATA_PATH / "X_test_processed.csv")

    y_train = pd.read_csv(DATA_PATH / "y_train.csv").squeeze("columns")
    y_test = pd.read_csv(DATA_PATH / "y_test.csv").squeeze("columns")

    return X_train, X_test, y_train, y_test


def find_best_threshold(X_train, y_train):

    model = LogisticRegression(
        max_iter=2000,
        random_state=42
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    # Generate out-of-fold probabilities using training data only
    probabilities = cross_val_predict(
        model,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1
    )[:, 1]

    results = []

    for threshold in [i / 100 for i in range(20, 61, 5)]:

        predictions = (probabilities >= threshold).astype(int)

        results.append({
            "threshold": threshold,
            "precision": precision_score(
                y_train, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_train, predictions, zero_division=0
            ),
            "f1": f1_score(
                y_train, predictions, zero_division=0
            ),
            "f2": fbeta_score(
                y_train, predictions, beta=2, zero_division=0
            )
        })

    results_df = pd.DataFrame(results)

    print("\n--- THRESHOLD COMPARISON ---")
    print(results_df.round(4).to_string(index=False))

    # F2 gives recall more importance than precision
    best_row = results_df.loc[results_df["f2"].idxmax()]

    best_threshold = float(best_row["threshold"])

    print("\nSelected threshold:", best_threshold)

    return best_threshold


def evaluate_threshold(
    threshold, X_train, X_test, y_train, y_test
):

    model = LogisticRegression(
        max_iter=2000,
        random_state=42
    )

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (probabilities >= threshold).astype(int)

    print("\n--- FINAL TEST EVALUATION ---")
    print("Threshold:", threshold)
    print("Precision:", round(
        precision_score(y_test, predictions), 4
    ))
    print("Recall:", round(
        recall_score(y_test, predictions), 4
    ))
    print("F1:", round(
        f1_score(y_test, predictions), 4
    ))
    print("F2:", round(
        fbeta_score(y_test, predictions, beta=2), 4
    ))
    print("ROC-AUC:", round(
        roc_auc_score(y_test, probabilities), 4
    ))

    print("\nConfusion matrix:")
    from sklearn.metrics import confusion_matrix
    print(confusion_matrix(y_test, predictions))

    joblib.dump(model, MODEL_PATH / "best_model.joblib")

    with open(MODEL_PATH / "model_threshold.json", "w") as file:
        json.dump({"threshold": threshold}, file, indent=4)

    print("\nModel and threshold saved.")


def main():

    X_train, X_test, y_train, y_test = load_data()

    threshold = find_best_threshold(X_train, y_train)

    evaluate_threshold(
        threshold,
        X_train,
        X_test,
        y_train,
        y_test
    )


if __name__ == "__main__":
    main()
