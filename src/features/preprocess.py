
import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer


# Paths
DATA_PATH = Path("data/raw/Telco-Customer-Churn.csv")
PROCESSED_PATH = Path("data/processed")
MODEL_PATH = Path("models")

PROCESSED_PATH.mkdir(parents=True, exist_ok=True)
MODEL_PATH.mkdir(parents=True, exist_ok=True)


# Feature definitions
NUMERIC_FEATURES = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod"
]

TARGET = "Churn"


def load_data():

    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")

    print("Original dataset:", df.shape)

    return df


def clean_data(df):

    # Convert TotalCharges to numeric
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"].astype(str).str.strip(),
        errors="coerce"
    )

    # Missing TotalCharges belong to zero-tenure customers
    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    # Remove customer identifier
    df = df.drop(columns=["customerID"])

    # Encode target
    df[TARGET] = df[TARGET].map({
        "No": 0,
        "Yes": 1
    })

    if df[TARGET].isna().any():
        raise ValueError("Unexpected target values found.")

    print("\nData cleaning completed.")
    print("Remaining missing values:", df.isnull().sum().sum())

    return df


def build_preprocessor():

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
        ]
    )

    return preprocessor


def split_data(df):

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\n--- DATA SPLIT ---")
    print("Training:", X_train.shape)
    print("Testing:", X_test.shape)

    return X_train, X_test, y_train, y_test


def preprocess_data(X_train, X_test):

    preprocessor = build_preprocessor()

    # Fit only on training data
    X_train_processed = preprocessor.fit_transform(X_train)

    # Apply the same transformations to testing data
    X_test_processed = preprocessor.transform(X_test)

    feature_names = preprocessor.get_feature_names_out()

    X_train_df = pd.DataFrame(
        X_train_processed,
        columns=feature_names,
        index=X_train.index
    )

    X_test_df = pd.DataFrame(
        X_test_processed,
        columns=feature_names,
        index=X_test.index
    )

    return X_train_df, X_test_df, preprocessor


def save_processed_data(
    X_train,
    X_test,
    y_train,
    y_test,
    preprocessor
):

    X_train.to_csv(
        PROCESSED_PATH / "X_train_processed.csv",
        index=False,
        encoding="utf-8"
    )

    X_test.to_csv(
        PROCESSED_PATH / "X_test_processed.csv",
        index=False,
        encoding="utf-8"
    )

    y_train.to_csv(
        PROCESSED_PATH / "y_train.csv",
        index=False,
        encoding="utf-8"
    )

    y_test.to_csv(
        PROCESSED_PATH / "y_test.csv",
        index=False,
        encoding="utf-8"
    )

    joblib.dump(
        preprocessor,
        MODEL_PATH / "preprocessing_pipeline.joblib"
    )

    print("\nProcessed datasets and pipeline saved.")


def main():

    df = load_data()

    df = clean_data(df)

    X_train, X_test, y_train, y_test = split_data(df)

    X_train_processed, X_test_processed, preprocessor = (
        preprocess_data(X_train, X_test)
    )

    save_processed_data(
        X_train_processed,
        X_test_processed,
        y_train,
        y_test,
        preprocessor
    )

    print("\n--- FINAL DATASET INFORMATION ---")
    print("Training features:", X_train_processed.shape)
    print("Testing features:", X_test_processed.shape)

    print("\nTraining target distribution:")
    print(y_train.value_counts())

    print("\nTesting target distribution:")
    print(y_test.value_counts())

    print("\nPreprocessing completed successfully!")


if __name__ == "__main__":
    main()
