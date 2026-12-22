import pandas as pd

def clean(df):
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)  # tenure = 0
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes", "No": "No", "Yes": "Yes"})
    return df.drop(columns=["customerID"], errors="ignore")
