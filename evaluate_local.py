"""Compare a trained model against the training median without remote tracking."""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score


def evaluate(root):
    folder = root / "data/processed"
    train = pd.read_csv(folder / "train_trans.csv", usecols=["time_taken"])
    test = pd.read_csv(folder / "test_trans.csv")
    actual = test.pop("time_taken")
    if train.empty or train.time_taken.isna().any() or len(actual) < 2 or actual.isna().any():
        raise ValueError("Need complete targets and at least two held-out rows")

    model = joblib.load(root / "models/model.joblib")
    predictions = model.predict(test)
    mae = float(mean_absolute_error(actual, predictions))
    baseline = float(mean_absolute_error(actual, [train.time_taken.median()] * len(actual)))
    return {
        "test_rows": len(actual),
        "mae_minutes": mae,
        "training_median_mae_minutes": baseline,
        "mae_improvement_minutes": baseline - mae,
        "r2": float(r2_score(actual, predictions)) if actual.nunique() > 1 else None,
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(__file__).resolve().parent), indent=2))
