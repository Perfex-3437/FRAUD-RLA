import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
file_path = BASE_DIR / "data" / "nibss_fraud_dataset.csv"
print("Loading original dataset...")
df = pd.read_csv(file_path)

# 1. FIX THE MISSING VALUES (Don't drop rows!)
# This fills any empty cells with 0 instead of deleting the row entirely
df = df.fillna(0)

# 2. Force everything to be 0 first, to start fresh
df['is_fraud'] = 0

# 3. Inject exactly 10% fraud
fraud_indices = df.sample(frac=0.10, random_state=42).index
num_frauds = len(fraud_indices)

print(f"Injecting fraud into {num_frauds} transactions...")

# 4. Update the labels
df.loc[fraud_indices, 'is_fraud'] = 1

# 5. Apply the Fraud Pattern (High Amount, High Risk)
new_amounts = np.random.uniform(5000, 50000, size=num_frauds)
df.loc[fraud_indices, 'amount'] = new_amounts
df.loc[fraud_indices, 'merchant_risk_score'] = np.random.uniform(0.8, 1.0, size=num_frauds)
df.loc[fraud_indices, 'velocity_score'] = np.random.uniform(0.8, 1.0, size=num_frauds)

# 6. Save
new_file_path = BASE_DIR / "data" / "nibss_fraud_fixed.csv"
df.to_csv(new_file_path, index=False)

print(f"✅ New dataset saved to {new_file_path}")
print(f"Total rows: {len(df)}")
print(f"Total fraud cases: {df['is_fraud'].sum()}")
print(f"Total safe cases: {(df['is_fraud'] == 0).sum()}")
