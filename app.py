from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_FILE = DATA_DIR / "energy_consumption_sample.csv"

ELECTRICITY_RATE_PER_KWH = 7.5
CO2_KG_PER_KWH = 0.82

app = Flask(__name__)


@dataclass
class EnergyModels:
    data: pd.DataFrame
    forecast_model: RandomForestRegressor
    anomaly_model: IsolationForest
    feature_columns: list[str]
    metrics: dict[str, float]


def generate_sample_data(days: int = 120) -> pd.DataFrame:
    """Create a realistic hourly dataset for a small building or household."""
    rng = np.random.default_rng(42)
    timestamps = pd.date_range(
        end=pd.Timestamp.now().floor("h"), periods=days * 24, freq="h"
    )
    df = pd.DataFrame({"timestamp": timestamps})
    hour = df["timestamp"].dt.hour
    weekday = df["timestamp"].dt.weekday
    is_weekend = weekday.isin([5, 6]).astype(int)

    outdoor_temp = (
        27
        + 7 * np.sin((hour - 13) / 24 * 2 * np.pi)
        + 2.5 * np.sin(df.index / (24 * 30) * 2 * np.pi)
        + rng.normal(0, 1.4, len(df))
    )
    humidity = np.clip(62 + rng.normal(0, 9, len(df)) - (outdoor_temp - 27) * 1.4, 28, 92)
    occupancy = np.where(
        (hour.between(8, 21)) & (is_weekend == 0),
        rng.integers(4, 13, len(df)),
        rng.integers(1, 7, len(df)),
    )
    occupancy = np.where(hour.between(0, 5), rng.integers(0, 3, len(df)), occupancy)

    ac = np.where((outdoor_temp > 28) & (occupancy > 2), rng.uniform(1.1, 3.6, len(df)), 0)
    lighting = np.where((hour < 7) | (hour > 18), rng.uniform(0.25, 1.2, len(df)), rng.uniform(0.05, 0.35, len(df)))
    appliances = rng.uniform(0.3, 1.4, len(df)) + np.where(hour.between(18, 22), 0.8, 0)
    computers = np.where((hour.between(9, 17)) & (is_weekend == 0), rng.uniform(0.4, 1.8, len(df)), rng.uniform(0.05, 0.4, len(df)))

    # Inject wasteful events: stuck AC, unnecessary night lighting, and random spikes.
    ac[260:274] += 2.7
    lighting[1380:1392] += 1.5
    spike_indices = rng.choice(len(df), size=18, replace=False)
    appliances[spike_indices] += rng.uniform(2.5, 5.5, size=len(spike_indices))

    total = ac + lighting + appliances + computers + rng.normal(0.08, 0.16, len(df))
    df["temperature_c"] = np.round(outdoor_temp, 2)
    df["humidity_pct"] = np.round(humidity, 2)
    df["occupancy"] = occupancy.astype(int)
    df["ac_kwh"] = np.round(np.clip(ac, 0, None), 3)
    df["lighting_kwh"] = np.round(np.clip(lighting, 0, None), 3)
    df["appliances_kwh"] = np.round(np.clip(appliances, 0, None), 3)
    df["computers_kwh"] = np.round(np.clip(computers, 0, None), 3)
    df["total_kwh"] = np.round(np.clip(total, 0.05, None), 3)
    return df


def load_energy_data() -> pd.DataFrame:
    DATA_DIR.mkdir(exist_ok=True)
    if not DATA_FILE.exists():
        generate_sample_data().to_csv(DATA_FILE, index=False)
    return pd.read_csv(DATA_FILE)


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    if "timestamp" not in df.columns:
        raise ValueError("Dataset must include a timestamp column.")
    if "total_kwh" not in df.columns:
        raise ValueError("Dataset must include a total_kwh column.")

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp", "total_kwh"]).drop_duplicates("timestamp")
    df = df.sort_values("timestamp").reset_index(drop=True)

    numeric_columns = [
        "temperature_c",
        "humidity_pct",
        "occupancy",
        "ac_kwh",
        "lighting_kwh",
        "appliances_kwh",
        "computers_kwh",
        "total_kwh",
    ]
    for column in numeric_columns:
        if column not in df.columns:
            df[column] = 0.0
        df[column] = pd.to_numeric(df[column], errors="coerce")
        df[column] = df[column].fillna(df[column].median())

    df["hour"] = df["timestamp"].dt.hour
    df["day"] = df["timestamp"].dt.day
    df["month"] = df["timestamp"].dt.month
    df["weekday"] = df["timestamp"].dt.weekday
    df["is_weekend"] = df["weekday"].isin([5, 6]).astype(int)
    df["lag_1h"] = df["total_kwh"].shift(1).bfill()
    df["lag_24h"] = df["total_kwh"].shift(24).bfill()
    df["rolling_24h_mean"] = df["total_kwh"].rolling(24, min_periods=1).mean()
    return df


def train_models(df: pd.DataFrame) -> EnergyModels:
    feature_columns = [
        "temperature_c",
        "humidity_pct",
        "occupancy",
        "hour",
        "day",
        "month",
        "weekday",
        "is_weekend",
        "lag_1h",
        "lag_24h",
        "rolling_24h_mean",
    ]
    X = df[feature_columns]
    y = df["total_kwh"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    forecast_model = RandomForestRegressor(
        n_estimators=180, random_state=42, min_samples_leaf=3
    )
    forecast_model.fit(X_train, y_train)
    predictions = forecast_model.predict(X_test)

    anomaly_columns = [
        "total_kwh",
        "ac_kwh",
        "lighting_kwh",
        "appliances_kwh",
        "computers_kwh",
        "hour",
        "occupancy",
        "temperature_c",
    ]
    anomaly_model = IsolationForest(
        n_estimators=160, contamination=0.035, random_state=42
    )
    anomaly_model.fit(df[anomaly_columns])
    df["is_anomaly"] = anomaly_model.predict(df[anomaly_columns]) == -1
    df["anomaly_score"] = anomaly_model.decision_function(df[anomaly_columns])

    metrics = {
        "mae": round(float(mean_absolute_error(y_test, predictions)), 3),
        "r2": round(float(r2_score(y_test, predictions)), 3),
    }
    return EnergyModels(df, forecast_model, anomaly_model, feature_columns, metrics)


def future_forecast(models: EnergyModels, hours: int = 24) -> list[dict]:
    df = models.data.copy()
    rows = []
    last_row = df.iloc[-1].copy()
    lag_24_values = df["total_kwh"].tail(24).tolist()

    for step in range(1, hours + 1):
        timestamp = last_row["timestamp"] + timedelta(hours=1)
        hour = timestamp.hour
        temp = 27 + 7 * np.sin((hour - 13) / 24 * 2 * np.pi)
        occupancy = 6 if 8 <= hour <= 21 else 2
        if timestamp.weekday() >= 5:
            occupancy = max(1, occupancy - 2)

        feature_row = {
            "temperature_c": temp,
            "humidity_pct": 62,
            "occupancy": occupancy,
            "hour": hour,
            "day": timestamp.day,
            "month": timestamp.month,
            "weekday": timestamp.weekday(),
            "is_weekend": int(timestamp.weekday() >= 5),
            "lag_1h": float(last_row["total_kwh"]),
            "lag_24h": float(lag_24_values[(step - 1) % 24]),
            "rolling_24h_mean": float(df["total_kwh"].tail(24).mean()),
        }
        predicted_kwh = float(models.forecast_model.predict(pd.DataFrame([feature_row]))[0])
        new_total = max(0.05, predicted_kwh)
        rows.append(
            {
                "timestamp": timestamp.strftime("%Y-%m-%d %H:%M"),
                "predicted_kwh": round(new_total, 2),
                "estimated_cost": round(new_total * ELECTRICITY_RATE_PER_KWH, 2),
                "estimated_co2": round(new_total * CO2_KG_PER_KWH, 2),
            }
        )
        last_row["timestamp"] = timestamp
        last_row["total_kwh"] = new_total
        df = pd.concat([df, pd.DataFrame([last_row])], ignore_index=True)
    return rows


def recommendation_engine(df: pd.DataFrame) -> list[dict]:
    recent = df.tail(24 * 30)
    monthly_kwh = float(recent["total_kwh"].sum())
    recommendations = []

    ac_share = recent["ac_kwh"].sum() / max(monthly_kwh, 1)
    if ac_share > 0.32:
        saving = recent["ac_kwh"].sum() * 0.14
        recommendations.append(
            build_recommendation(
                "Reduce AC runtime by 30 minutes per day",
                "Air conditioning is the largest controllable load in the latest month.",
                saving,
                "High",
            )
        )

    night_lighting = recent[recent["hour"].isin([0, 1, 2, 3, 4, 5])]["lighting_kwh"].sum()
    if night_lighting > recent["lighting_kwh"].sum() * 0.2:
        recommendations.append(
            build_recommendation(
                "Switch off unused night lighting",
                "Lighting remains active during low-occupancy hours.",
                night_lighting * 0.35,
                "Medium",
            )
        )

    peak_use = recent[recent["hour"].isin([18, 19, 20, 21])]["appliances_kwh"].sum()
    if peak_use > recent["appliances_kwh"].sum() * 0.28:
        recommendations.append(
            build_recommendation(
                "Shift washing, charging, or lab equipment to off-peak hours",
                "Evening appliance usage creates repeated peak demand.",
                peak_use * 0.12,
                "Medium",
            )
        )

    anomaly_waste = recent.loc[recent["is_anomaly"], "total_kwh"].sum()
    if anomaly_waste:
        recommendations.append(
            build_recommendation(
                "Investigate abnormal spikes immediately",
                "The anomaly detector found unusual consumption events in recent data.",
                anomaly_waste * 0.18,
                "High",
            )
        )

    if not recommendations:
        recommendations.append(
            build_recommendation(
                "Maintain current schedule and monitor weekly",
                "Consumption is stable with no major waste pattern detected.",
                monthly_kwh * 0.03,
                "Low",
            )
        )
    return recommendations[:5]


def build_recommendation(title: str, reason: str, kwh_saving: float, priority: str) -> dict:
    return {
        "title": title,
        "reason": reason,
        "priority": priority,
        "monthly_kwh_saving": round(float(kwh_saving), 1),
        "monthly_money_saving": round(float(kwh_saving * ELECTRICITY_RATE_PER_KWH), 2),
        "monthly_co2_reduction": round(float(kwh_saving * CO2_KG_PER_KWH), 2),
    }


def build_dashboard_payload(models: EnergyModels) -> dict:
    df = models.data
    recent = df.tail(24 * 30)
    last_48 = df.tail(48)
    monthly_kwh = float(recent["total_kwh"].sum())
    total_cost = monthly_kwh * ELECTRICITY_RATE_PER_KWH
    total_co2 = monthly_kwh * CO2_KG_PER_KWH
    peak_row = recent.loc[recent["total_kwh"].idxmax()]

    appliances = {
        "AC": round(float(recent["ac_kwh"].sum()), 1),
        "Lighting": round(float(recent["lighting_kwh"].sum()), 1),
        "Appliances": round(float(recent["appliances_kwh"].sum()), 1),
        "Computers": round(float(recent["computers_kwh"].sum()), 1),
    }
    anomaly_rows = df[df["is_anomaly"]].tail(8)

    return {
        "summary": {
            "monthly_kwh": round(monthly_kwh, 1),
            "monthly_cost": round(total_cost, 2),
            "monthly_co2": round(total_co2, 2),
            "peak_usage": round(float(peak_row["total_kwh"]), 2),
            "peak_time": peak_row["timestamp"].strftime("%d %b, %I:%M %p"),
            "anomalies": int(recent["is_anomaly"].sum()),
            "mae": models.metrics["mae"],
            "r2": models.metrics["r2"],
        },
        "usage_series": {
            "labels": last_48["timestamp"].dt.strftime("%d %b %H:%M").tolist(),
            "values": last_48["total_kwh"].round(2).tolist(),
        },
        "forecast": future_forecast(models),
        "appliances": appliances,
        "recommendations": recommendation_engine(df),
        "anomalies": [
            {
                "timestamp": row["timestamp"].strftime("%d %b %Y, %I:%M %p"),
                "total_kwh": round(float(row["total_kwh"]), 2),
                "likely_cause": likely_anomaly_cause(row),
            }
            for _, row in anomaly_rows.iterrows()
        ],
    }


def likely_anomaly_cause(row: pd.Series) -> str:
    appliance_loads = {
        "AC": row["ac_kwh"],
        "lighting": row["lighting_kwh"],
        "appliances": row["appliances_kwh"],
        "computers": row["computers_kwh"],
    }
    main_load = max(appliance_loads, key=appliance_loads.get)
    if row["hour"] < 6 and row["total_kwh"] > 3:
        return f"High overnight load from {main_load}"
    return f"Unexpected spike led by {main_load}"


models = train_models(preprocess(load_energy_data()))


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/dashboard")
def dashboard():
    return jsonify(build_dashboard_payload(models))


@app.route("/api/simulate", methods=["POST"])
def simulate():
    payload = request.get_json(silent=True) or {}
    ac_reduction = float(payload.get("ac_reduction", 10))
    lighting_reduction = float(payload.get("lighting_reduction", 10))
    appliance_shift = float(payload.get("appliance_shift", 8))

    recent = models.data.tail(24 * 30)
    saved_kwh = (
        recent["ac_kwh"].sum() * ac_reduction / 100
        + recent["lighting_kwh"].sum() * lighting_reduction / 100
        + recent["appliances_kwh"].sum() * appliance_shift / 100
    )
    return jsonify(
        {
            "saved_kwh": round(float(saved_kwh), 1),
            "saved_money": round(float(saved_kwh * ELECTRICITY_RATE_PER_KWH), 2),
            "reduced_co2": round(float(saved_kwh * CO2_KG_PER_KWH), 2),
        }
    )


@app.route("/upload", methods=["POST"])
def upload():
    global models
    file = request.files.get("file")
    if not file:
        return jsonify({"error": "Upload a CSV file."}), 400
    try:
        uploaded = pd.read_csv(file)
        models = train_models(preprocess(uploaded))
        return jsonify({"message": "Dataset uploaded and models retrained."})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
    app.run(debug=True)
