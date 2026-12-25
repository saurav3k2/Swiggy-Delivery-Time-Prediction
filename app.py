"""Delivery time API. Load remote artifacts only for valid predictions."""

import json
import os
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sklearn import config_context
from sklearn.pipeline import Pipeline

from scripts.data_clean_utils import perform_data_cleaning

ROOT = Path(__file__).resolve().parent
app = FastAPI(title="Delivery time prediction")


class Data(BaseModel):
    ID: str
    Delivery_person_ID: str
    Delivery_person_Age: str
    Delivery_person_Ratings: str
    Restaurant_latitude: float
    Restaurant_longitude: float
    Delivery_location_latitude: float
    Delivery_location_longitude: float
    Order_Date: str
    Time_Orderd: str
    Time_Order_picked: str
    Weatherconditions: str
    Road_traffic_density: str
    Vehicle_condition: int
    Type_of_order: str
    Type_of_vehicle: str
    multiple_deliveries: str
    Festival: str
    City: str


@lru_cache(maxsize=1)
def load_pipeline():
    import dagshub
    import mlflow

    token = (os.getenv("DAGSHUB_USER_TOKEN") or os.getenv("DAGSHUB_PAT")
             or os.getenv("DAGSHUB_TOKEN"))
    if token:
        os.environ["DAGSHUB_USER_TOKEN"] = token
        dagshub.auth.add_app_token(token)
    dagshub.init(repo_owner="saurav3k2", repo_name="Swiggy-Delivery-Time-Prediction",
                 mlflow=True)
    mlflow.set_tracking_uri(
        "https://dagshub.com/saurav3k2/Swiggy-Delivery-Time-Prediction.mlflow"
    )
    with (ROOT / "run_information.json").open(encoding="utf-8") as stream:
        model_name = json.load(stream)["model_name"]
    model = mlflow.sklearn.load_model(f"models:/{model_name}/Production")
    preprocessor = joblib.load(ROOT / "models" / "preprocessor.joblib")
    return Pipeline([("preprocess", preprocessor), ("regressor", model)])


@app.get("/")
def home():
    return "Welcome to the Swiggy Food Delivery Time Prediction App"


@app.post("/predict")
def do_predictions(data: Data) -> float:
    # Preserve the original order schema, including Time_Orderd.
    row = data.model_dump() if hasattr(data, "model_dump") else data.dict()
    try:
        features = perform_data_cleaning(pd.DataFrame([row]))
    except (ValueError, OverflowError) as exc:
        raise HTTPException(422, "Invalid order date, time or numeric field") from exc
    if features.empty:
        raise HTTPException(422, "Order outside the supported feature range")

    with config_context(transform_output="pandas"):
        return float(load_pipeline().predict(features)[0])


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
