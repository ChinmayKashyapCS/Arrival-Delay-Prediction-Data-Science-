import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("data/cleaned_data.csv")

# Histogram
df.hist(figsize=(12,8))
plt.savefig("eda/hist.png")

# Correlation
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(), annot=True)
plt.savefig("eda/corr.png")

# Scatter
sns.scatterplot(x="traffic_rate", y="delay", data=df)
plt.savefig("eda/scatter.png")

print("EDA Completed!")