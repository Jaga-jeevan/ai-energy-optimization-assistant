from pathlib import Path

import numpy as np
import pandas as pd


DATA_DIR = Path("data")
OUTPUT_FILE = DATA_DIR / "energy_consumption_sample.csv"


def generate_sample_data(days: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    timestamps = pd.date_range(
        end=pd.Timestamp.now().floor("h"), periods=days * 24, freq="h"
    )
    df = pd.DataFrame({"timestamp": timestamps})
    hour = df["timestamp"].dt.hour
    weekday = df["timestamp"].dt.weekday
    is_weekend = weekday.isin([5, 6]).astype(int)

    temperature = (
        27
        + 7 * np.sin((hour - 13) / 24 * 2 * np.pi)
        + 2.5 * np.sin(df.index / (24 * 30) * 2 * np.pi)
        + rng.normal(0, 1.4, len(df))
    )
    humidity = np.clip(62 + rng.normal(0, 9, len(df)) - (temperature - 27) * 1.4, 28, 92)
    occupancy = np.where(
        (hour.between(8, 21)) & (is_weekend == 0),
        rng.integers(4, 13, len(df)),
        rng.integers(1, 7, len(df)),
    )
    occupancy = np.where(hour.between(0, 5), rng.integers(0, 3, len(df)), occupancy)

    ac = np.where((temperature > 28) & (occupancy > 2), rng.uniform(1.1, 3.6, len(df)), 0)
    lighting = np.where((hour < 7) | (hour > 18), rng.uniform(0.25, 1.2, len(df)), rng.uniform(0.05, 0.35, len(df)))
    appliances = rng.uniform(0.3, 1.4, len(df)) + np.where(hour.between(18, 22), 0.8, 0)
    computers = np.where((hour.between(9, 17)) & (is_weekend == 0), rng.uniform(0.4, 1.8, len(df)), rng.uniform(0.05, 0.4, len(df)))

    ac[260:274] += 2.7
    lighting[1380:1392] += 1.5
    spike_indices = rng.choice(len(df), size=18, replace=False)
    appliances[spike_indices] += rng.uniform(2.5, 5.5, size=len(spike_indices))

    total = ac + lighting + appliances + computers + rng.normal(0.08, 0.16, len(df))
    df["temperature_c"] = np.round(temperature, 2)
    df["humidity_pct"] = np.round(humidity, 2)
    df["occupancy"] = occupancy.astype(int)
    df["ac_kwh"] = np.round(np.clip(ac, 0, None), 3)
    df["lighting_kwh"] = np.round(np.clip(lighting, 0, None), 3)
    df["appliances_kwh"] = np.round(np.clip(appliances, 0, None), 3)
    df["computers_kwh"] = np.round(np.clip(computers, 0, None), 3)
    df["total_kwh"] = np.round(np.clip(total, 0.05, None), 3)
    return df


if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    generate_sample_data().to_csv(OUTPUT_FILE, index=False)
    print(f"Created {OUTPUT_FILE}")
