from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import pickle

model = pickle.load(open("credit_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

app = FastAPI()

class Applicant(BaseModel):
    features: list

@app.post("/predict")
def predict(data: Applicant):
    arr = np.array(data.features).reshape(1, -1)
    arr = scaler.transform(arr)
    pred = model.predict(arr)[0]
    return {"status": "Approved" if pred == 1 else "Rejected"}

@app.get("/")
def home():
    return {"message": "API Running"}

