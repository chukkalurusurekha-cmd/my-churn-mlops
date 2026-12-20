# Churn Prediction MLOps

Customer churn prediction with FastAPI and MLflow tracking.

## Setup
pip install -r requirements.txt

## Run
py -m src.generate_data
py -m src.train
py -m uvicorn src.app:app

API docs: http://127.0.0.1:8000/docs

## Stack
Python, scikit-learn, MLflow, FastAPI
