import pandas as pd
import numpy as np
from pathlib import Path

DATA_PATH = Path("data/raw/Telco-Customer-Churn.csv")

def load_data():
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    return df

def inspect_data(df):
    print("\n--- DATASET SHAPE ---")
    print(df.shape)
    print("\n--- FIRST 5 ROWS ---")
    print(df.head())
    print("\n--- COLUMN INFORMATION ---")
    print(df.info())
    print("\n--- MISSING VALUES ---")
    print(df.isnull().sum())
    print("\n--- DUPLICATE ROWS ---")
    print(df.duplicated().sum())

    print("\n--- TARGET VARIABLE DISTRIBUTION ---")
    print(df['Churn'].value_counts())


    print("\n--- NUMERICAL FEATURES STATISTICS ---")
    print(df.describe())

    print("\n--- GROUPED STATISTICS BY TARGET VARIABLE ---")
    print(df.groupby('Churn').describe())


    

    print("\n --- stayed rate ---")
    total_customers = len(df)
    stayed_customers = (df["Churn"] == "No").sum()
    stayed_rate = (stayed_customers / total_customers) * 100 
    print(f" stayed rate: {stayed_rate:.2f}%")

    print("\n --- churned rate ---")
    churned_customers = (df["Churn"] == "Yes").sum()
    churned_rate = (churned_customers / total_customers ) *100
    print(f" churned rate : {churned_rate:.2f}%")




def main():
    df = load_data()
    inspect_data(df)

if __name__ == "__main__":
    main()