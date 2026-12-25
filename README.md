# Swiggy delivery time prediction

Estimate delivery time in minutes using traffic, weather, distance and rider features. This independent project uses the actual pickup timestamp, so it can produce an estimate after pickup. Predicting at checkout would require a different feature set.

[Feature engineering](src/data/data_cleaning.py) · [Model training](src/models/train.py) · [MLflow evaluation](src/models/evaluation.py) · [FastAPI service](app.py)

## Check the evaluation math

Run these commands from the project root in a Python 3.12 virtual environment. The [tests](test_evaluate_local.py) fit a small regression model on synthetic data, then verify error calculations, constant targets and insufficient test data. No cloud account or delivery records are required.

```bash
python -m pip install "pandas>=2.2,<3" scikit-learn==1.5.2 joblib
python -m unittest -v test_evaluate_local
```

## Train and evaluate locally

Place an authorized copy of the dataset at `data/raw/swiggy.csv` with the original field names, including `Time_taken(min)`. If you have access to the DVC remote, you can restore the tracked dataset instead.

```bash
python -m pip install -r requirements-dev.txt "pandas>=2.2,<3" PyYAML
dvc repro train
python evaluate_local.py
```

The [local evaluator](evaluate_local.py) compares the fitted model against a constant estimate computed from the training median. It reads the transformed train and test splits under `data/processed/` and the matching `models/model.joblib`. Use only trusted artifacts from the same run.

| Output | Interpretation |
| --- | --- |
| `mae_minutes` | Mean absolute prediction error on the test split |
| `training_median_mae_minutes` | Error from always predicting the training median |
| `mae_improvement_minutes` | Baseline error minus model error. A positive value favors the model. |
| `r2` | Test R², or null for constant targets |
| `test_rows` | Number of scored orders after preprocessing |

## Modeling decisions

1. The [DVC pipeline](dvc.yaml) cleans delivery records, computes pickup delays and calculates straight-line distance. [Parameters](params.yaml) reserve 25% of rows for testing.
2. The [preprocessor](src/features/data_preprocessing.py) fits numeric scaling and categorical encoders on training data.
3. Five-fold stacking combines Random Forest and LightGBM predictions with linear regression. A target transformer maps predictions back to minutes.
4. The remote evaluation and registration stages write to DagsHub. Registration puts a version in Staging. The API requests Production, which requires a separate promotion.

## Serving

Use a separate environment with [serving dependencies](requirements-dockers.txt), a matching `models/preprocessor.joblib`, `run_information.json` and access to the Production model. Configure the DagsHub destination in [app.py](app.py) and provide authentication through the environment.

```bash
python -m pip install -r requirements-dockers.txt
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open [the interactive API](http://127.0.0.1:8000/docs) for the full request schema. Send one order to `POST /predict` using the original spelling `Time_Orderd`. The response is a numeric delivery time estimate.

## Limitations

The current cleaning rules can exclude orders placed during the midnight hour and distances of 25 km or more. Report the scored sample size alongside each metric. To test future performance, use a chronological holdout and refit preprocessing inside each validation fold.

## License and attribution

The original README identifies the project as MIT licensed. The [license file](LICENSE) is empty. Confirm the terms with the author before reuse.

Project structure adapted from [Cookiecutter Data Science](https://github.com/drivendataorg/cookiecutter-data-science).
