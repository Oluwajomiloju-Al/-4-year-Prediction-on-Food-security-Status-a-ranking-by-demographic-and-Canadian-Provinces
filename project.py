import pandas as pd
import numpy as np
from datetime import datetime

from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from statsmodels.tsa.arima.model import ARIMA


# LOAD DATA

def load_data():
    return pd.read_csv("Food_data.csv")


# PREPROCESS

def preprocess(df):
    df = df[df["Household food security status"] != "Food secure"]

    df_grouped = df.groupby(["GEO", "REF_DATE"]).agg({
        "VALUE": "sum",
        "Avg_Food_Price_Province": "mean"
    }).reset_index()

    return df_grouped


def forecast_prices(df):
    forecast_data = []
    provinces = df["GEO"].unique()

    for prov in provinces:
        sub = df[df["GEO"] == prov].sort_values("REF_DATE")
        prices = sub["Avg_Food_Price_Province"].values

        try:
            model = ARIMA(prices, order=(1,1,1))
            model_fit = model.fit()
            forecast = model_fit.forecast(steps=4)
        except:
            forecast = [prices[-1]] * 4

        years = [2023, 2024, 2025, 2026]

        for year, price in zip(years, forecast):
            forecast_data.append({
                "GEO": prov,
                "REF_DATE": year,
                "Forecasted_Price": price
            })

    return pd.DataFrame(forecast_data)


# TRAIN MODEL

def train_model(df):
    le = LabelEncoder()
    df["GEO_code"] = le.fit_transform(df["GEO"])

    X = df[["REF_DATE", "GEO_code", "Avg_Food_Price_Province"]]
    y = df["VALUE"]

    model = RandomForestRegressor(n_estimators=150, random_state=42)
    model.fit(X, y)

    return model, le


# PREDICT MULTI-YEAR
def predict_future(model, le, price_forecast):
    results = []

    for _, row in price_forecast.iterrows():
        geo_code = le.transform([row["GEO"]])[0]

        X_pred = np.array([[row["REF_DATE"], geo_code, row["Forecasted_Price"]]])
        pred = model.predict(X_pred)[0]

        results.append({
            "Province": row["GEO"],
            "Year": row["REF_DATE"],
            "Predicted_Food_Insecure_Persons": round(pred, 2)
        })

    return pd.DataFrame(results)

# CLASSIFY RISK

def classify_risk(value):
    if value > 50000:
        return "High Risk"
    elif value > 20000:
        return "Medium Risk"
    else:
        return "Low Risk"

# FINAL RANKING (2026 ONLY)

def get_2026_ranking(df):
    df_2026 = df[df["Year"] == 2026].copy()

    df_2026["Risk_Level"] = df_2026["Predicted_Food_Insecure_Persons"].apply(classify_risk)

    df_2026 = df_2026.sort_values(by="Predicted_Food_Insecure_Persons", ascending=False)

    df_2026 = df_2026.drop_duplicates(subset=["Province"])

    return df_2026.head(10)


def generate_summary(df_ranked):
    total = df_ranked["Predicted_Food_Insecure_Persons"].sum()

    top3 = df_ranked.head(3)

    print("\n SUMMARY INSIGHTS")
    print("-" * 40)

    print(f"Total estimated food-insecure persons (Top 10): {int(total)}")

    print("\nTop 3 Provinces:")
    for _, row in top3.iterrows():
        print(f"- {row['Province']} ({row['Risk_Level']}) → {int(row['Predicted_Food_Insecure_Persons'])}")

    print("\nInsight:")
    print("Larger provinces dominate due to population size. Policy focus should consider per-capita adjustments.")

# DISPLAY RESULTS

def display_results(df_ranked, df_all):
    print("\n" + "="*60)
    print("FOOD SECURITY FORECAST (2023–2026)")
    print("="*60)

    print(df_all.head(20))

    print("\n" + "="*60)
    print("2026 PROVINCIAL RANKING (TOP 10)")
    print("="*60)

    print(df_ranked.to_string(index=False))

# -----------------------------
# MAIN
# -----------------------------
def run_agent():
    df = load_data()
    df = preprocess(df)

    price_forecast = forecast_prices(df)

    model, le = train_model(df)

    predictions = predict_future(model, le, price_forecast)

    ranking_2026 = get_2026_ranking(predictions)

    display_results(ranking_2026, predictions)

    generate_summary(ranking_2026)


if __name__ == "__main__":
    run_agent()