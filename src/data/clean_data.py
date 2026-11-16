import pandas as pd
from pathlib import Path

data_path = Path("data/raw/Telco-Customer-Churn.csv")

def load_data():
    return pd.read_csv(data_path, encoding="utf-8-sig")

def investigate_missing_values(df):
    print("\n --- total charges investigation---")
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"].astype(str).str.strip(),errors="coerce"
    )
    missing_rows = df[df["TotalCharges"].isna()]
    print("Missing values:", len(missing_rows))

    print("\nCustomes with missing TotalCharges:")
    print(missing_rows[["customerID", "tenure","TotalCharges"]])

    print("\nTenure values of missing rows:")
    print(missing_rows["tenure"].value_counts())
    return df

def main():
    df = load_data()
    df = investigate_missing_values(df)

if __name__ == "__main__":
    main()
