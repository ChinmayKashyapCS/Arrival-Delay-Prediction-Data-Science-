import pandas as pd
import numpy as np
import random

np.random.seed(42)

n = 2000

def random_lat():
    return np.random.uniform(12.8, 13.2)

def random_lon():
    return np.random.uniform(77.4, 77.8)

data = {
    "trip_id": range(n),
    "driver_id": np.random.randint(1000, 1100, n),
    "customer_id": np.random.randint(2000, 3000, n),
    "pickup_lat": [random_lat() for _ in range(n)],
    "pickup_lon": [random_lon() for _ in range(n)],
    "drop_lat": [random_lat() for _ in range(n)],
    "drop_lon": [random_lon() for _ in range(n)],
    "predicted_time": np.random.randint(5, 60, n),
    "actual_time": np.random.randint(5, 80, n),
    "traffic_rate": np.random.uniform(0, 100, n),
    "driver_rating": np.random.uniform(1, 5, n),
    "review_score": np.random.randint(1, 10, n),
}

df = pd.DataFrame(data)

# Delay
df["delay"] = df["actual_time"] - df["predicted_time"]

# Delay reason (target)
def reason(row):
    if row["traffic_rate"] > 70:
        return "Traffic"
    elif row["delay"] > 10:
        return "Driver_Lazy"
    else:
        return "On_Time"

df["delay_reason"] = df.apply(reason, axis=1)

# Introduce missing values
for col in df.columns:
    df.loc[df.sample(frac=0.15).index, col] = np.nan

print("\n✅ Dataset Generated Successfully!\n")

print("📊 Dataset Info:")
print(f"Rows: {df.shape[0]}")
print(f"Columns: {df.shape[1]}")

print("\n🔍 Missing Values:")
print(df.isnull().sum())

print("\n📌 Sample Data:")
print(df.head())

df.to_csv("data/uber_data.csv", index=False)
print("Dataset Created!")