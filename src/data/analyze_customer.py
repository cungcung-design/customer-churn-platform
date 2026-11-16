import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

data_path = Path ("data/raw/Telco-Customer-Churn.csv")
output_path = Path ("data/processed")

output_path.mkdir(parents=True, exist_ok=True)

def load_data():
    return pd.read_csv(data_path, encoding="utf-8-sig")

def analyze_customer_behavior(df):
    print("\n--- average tenure by churn---")
    tenure_analysis = df.groupby("Churn")["tenure"].mean()
    print(tenure_analysis.round(2))

    print("\n---average monthly charge by churn---")
    charges_analysis = df.groupby("Churn")["MonthlyCharges"].mean()
    print(charges_analysis.round(2))

    print("\n--- inavlid total charges ---")
    total_charges  = pd.to_numeric(
        df["TotalCharges"].astype(str).str.strip(),
        errors="coerce"
    )
    print("invalid values:" , total_charges.isna().sum())

def investiage_total_charges(df):
    print("\n--- total charges investigation ---")

    charges = df["TotalCharges"].astype(str).str.strip()
    numeric_charges= pd.to_numeric(charges, errors="coerce")

    print("Ivalid or blank values:", numeric_charges.isna().sum())
    print("Original data types:", df["TotalCharges"].dtype)

    return numeric_charges

def create_visualizations(df):
    sns.set_theme(style="whitegrid")

    #1 churn distribution
    plt.figure(figsize=(7,5))
    sns.countplot(data=df,x="Churn")
    plt.title("Customer Churn Distribution")
    plt.savefig(output_path / "churn_distribution.png")
    plt.close()

    #2 churn by contract
    plt.figure(figsize=(8,5))
    sns.countplot(data=df, x="Contract", hue="Churn")
    plt.title("Customer Churn By Contract")
    plt.savefig(output_path / "churn_by_contract.png")

def analyze_churn_rate(df):
    print("\n--- churn rate ---")

    churn_rate = df["Churn"].value_counts(normalize=True) * 100
    print("\n --- churn by contract ---")

    contract_churn = pd.crosstab(
        df["Contract"],
        df["Churn"],
        normalize="index"
    ) * 100
    print(contract_churn.round(2))

def main():
    df= load_data()
    df["TotalCharges_numeric"]  = investiage_total_charges(df)

    analyze_churn_rate(df)
    analyze_customer_behavior(df)
    create_visualizations(df)

    print("\nEDA completed.")

if __name__ == "__main__":
    main()