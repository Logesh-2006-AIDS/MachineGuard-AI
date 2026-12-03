from pathlib import Path
from ucimlrepo import fetch_ucirepo

# Define dataset storage location
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "raw" / "ai4i2020.csv"

# Fetch dataset from UCI
print("Downloading dataset...")

dataset = fetch_ucirepo(id=601)

# Get the original dataset
df = dataset.data.original

# Create directory if it does not exist
DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

# Save dataset
df.to_csv(DATA_PATH, index=False)

print("Dataset downloaded successfully!")
print(f"Dataset location: {DATA_PATH}")
print(f"Dataset shape: {df.shape}")