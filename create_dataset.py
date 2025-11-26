import pandas as pd
import numpy as np

np.random.seed(42)

rows = 500

data = {
    "age": np.random.randint(18, 70, rows),
    "income": np.random.randint(20000, 200000, rows),
    "credit_score": np.random.randint(300, 850, rows),
    "debt": np.random.randint(0, 100000, rows),
    "employment_status": np.random.randint(0, 3, rows),  # 0-unemployed,1-employed,2-self
    "marital_status": np.random.randint(0, 2, rows),     # 0-single,1-married
}

# RULE FOR APPROVAL
approval = []

for i in range(rows):
    score = 0
    if data["income"][i] > 50000: score += 1
    if data["credit_score"][i] > 650: score += 1
    if data["debt"][i] < 30000: score += 1
    if data["employment_status"][i] == 1: score += 1

    approval.append(1 if score >= 3 else 0)

data["approved"] = approval

df = pd.DataFrame(data)
df.to_csv("credit_data.csv", index=False)

print("Dataset created successfully: credit_data.csv")
print(df.head())
