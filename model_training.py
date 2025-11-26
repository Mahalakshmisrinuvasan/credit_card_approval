# -------------------------------------------------------------
# CREDIT CARD APPROVAL PREDICTION - MODEL TRAINING FILE
# -------------------------------------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier


# -------------------------------------------------------------
# STEP 1: LOAD DATA
# -------------------------------------------------------------
df = pd.read_csv("credit_data.csv")
print("Dataset Loaded Successfully")
print(df.head())


# -------------------------------------------------------------
# STEP 2: HANDLE MISSING VALUES
# -------------------------------------------------------------
df = df.replace('?', np.nan)
df = df.fillna(df.median(numeric_only=True))
df = df.fillna(df.mode().iloc[0])


# -------------------------------------------------------------
# STEP 3: ENCODE CATEGORICAL DATA
# -------------------------------------------------------------
label = LabelEncoder()

for col in df.columns:
    if df[col].dtype == "object":
        df[col] = label.fit_transform(df[col])


# -------------------------------------------------------------
# STEP 4: SPLIT X AND y
# -------------------------------------------------------------
target_column = "approved"
X = df.drop(target_column, axis=1)
y = df[target_column]


# -------------------------------------------------------------
# STEP 5: TRAIN/TEST SPLIT
# -------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)


# -------------------------------------------------------------
# STEP 6: SCALE DATA
# -------------------------------------------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# -------------------------------------------------------------
# STEP 7: TRAIN MODELS & PICK BEST
# -------------------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),
    "Gradient Boosting": GradientBoostingClassifier(),
    "XGBoost": XGBClassifier(eval_metric="logloss")
}

results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    results[name] = acc
    print(f"{name} = {acc*100:.2f}% accuracy")

# Best model
best_model_name = max(results, key=results.get)
print("\nBest Model:", best_model_name)


# -------------------------------------------------------------
# STEP 8: SAVE FINAL MODEL
# -------------------------------------------------------------
final_model = RandomForestClassifier()
final_model.fit(X_train, y_train)

pickle.dump(final_model, open("credit_model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))

print("\nModel & Scaler Saved Successfully!")
