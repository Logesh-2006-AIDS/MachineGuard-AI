from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT_DIR / "data" / "raw" / "ai4i2020.csv"
OUTPUT_DIR = ROOT_DIR / "artifacts" / "eda"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

# 1. Machine failure distribution
plt.figure(figsize=(7, 5))

sns.countplot(data=df, x="Machine failure")

plt.title("Machine Failure Distribution")
plt.xlabel("Machine Status (0 = Healthy, 1 = Failure)")
plt.ylabel("Number of Records")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "failure_distribution.png")
plt.close()

# 2. Machine type distribution
plt.figure(figsize=(7, 5))

sns.countplot(data=df, x="Type")

plt.title("Machine Type Distribution")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "machine_type_distribution.png")
plt.close()

# 3. Correlation heatmap
columns = [
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear",
    "Machine failure"
]

plt.figure(figsize=(10, 7))

sns.heatmap(
    df[columns].corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "correlation_heatmap.png")
plt.close()

# 4. Torque vs rotational speed
plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x="Rotational speed",
    y="Torque",
    hue="Machine failure",
    alpha=0.6
)

plt.title("Torque vs Rotational Speed")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "torque_vs_speed.png")
plt.close()

print("Data visualization completed successfully!")
print(f"Charts saved at: {OUTPUT_DIR}")