import pandas as pd

df = pd.read_csv("data/final_imputed_data.csv")

# Honesty score (1–10)
df["honesty"] = 10 - (df["delay"] / df["delay"].max()) * 10
df["honesty"] = df["honesty"].clip(1,10)

# Distance feature
df["distance"] = ((df["pickup_lat"] - df["drop_lat"])**2 + 
                  (df["pickup_lon"] - df["drop_lon"])**2)**0.5

df.to_csv("data/featured_data.csv", index=False)
print("Feature Engineering Done!")