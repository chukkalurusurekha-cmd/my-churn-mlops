from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(title="Churn Prediction API")
model = joblib.load("models/model.joblib")


class Customer(BaseModel):
    tenure: int
    monthly_charges: float
    support_calls: int


@app.get("/")
def home():
    return {"status": "ok"}


@app.post("/predict")
def predict(c: Customer):
    df = pd.DataFrame([c.model_dump()])
    pred = int(model.predict(df)[0])
    prob = float(model.predict_proba(df)[0][1])
    return {"churn": pred, "probability": round(prob, 3)}
