import pandas as pd
import numpy as np
from pathlib import Path

# Generate customer information
np.random.seed(42)

tenure = np.random.randint(1, 72, 100)
monthly_charges = np.random.uniform(20, 120, 100)
support_calls = np.random.randint(0, 10, 100)
churn = np.random.randint(0, 2, 100)

# Create dataset
data = {
    "tenure": tenure,
    "monthly_charges": monthly_charges,
    "support_calls": support_calls,
    "churn": churn
}

df = pd.DataFrame(data)

# Save customer data
Path("data").mkdir(exist_ok=True)
df.to_csv("data/train.csv", index=False)

print(df.head())
print("Customer data generated successfully")


