# Swiggy delivery time prediction

Estimate delivery time in minutes from a single order after the courier has picked it up. This is an independent portfolio project. Pickup time is an input, so the model cannot provide an estimate at checkout without a different feature set.

[Feature engineering](src/data/data_cleaning.py) · [Training](src/models/train.py) · [Evaluation](src/models/evaluation.py) · [FastAPI service](app.py)

## Run the offline checks

From the repository root in a Python 3.12 virtual environment, run these commands. The API tests use the real request schema and cleaning code with a stand-in for the trained pipeline. They require no DagsHub login, model files or cloud storage.

```bash
python -m pip install "fastapi>=0.115,<0.130" "httpx>=0.27,<0.29" "pandas>=2.2,<3" scikit-learn==1.5.2 joblib
python -m unittest discover -s tests -p test_delivery_contract.py -v
```

The [test order](tests/test_delivery_contract.py) shows the exact field names and types, including the dataset spelling `Time_Orderd`. Tests cover orders placed at midnight, pickup across midnight, malformed inputs and requests outside the supported range.

## How it works

1. [Clean](src/data/data_cleaning.py) order records, calculate pickup delay and straight-line distance, and derive time-of-day and traffic features.
2. Split the data using [params.yaml](params.yaml) and fit scaling and categorical encoding on the training partition.
3. Combine Random Forest and LightGBM predictions with a linear regression model using five-fold stacking. A target transformer converts predictions back to minutes.
4. Track the run in MLflow and register the model in Staging. The API loads the Production version and the corresponding local preprocessor on its first valid prediction.

## Reproduce training

Use a separate environment for training. Place an authorized copy of the original dataset at `data/raw/swiggy.csv` with the target column `Time_taken(min)`. If the dataset is DVC-tracked and you have remote access, restore it with DVC. Do not commit raw records or credentials.

```bash
python -m pip install -r requirements-dev.txt "pandas>=2.2,<3" PyYAML
dvc repro train
```

The [DVC graph](dvc.yaml) writes the fitted preprocessor and model under `models/`. The subsequent evaluation and registration stages write to DagsHub. Before running them, check the tracking destination in the scripts and configure credentials for an authorized project.

```bash
dvc repro evaluation
# Only when registration is intended
dvc repro register_model
```

### Read the results

| MLflow metric | Interpretation |
| --- | --- |
| `test_mae` | Average absolute error in minutes on the held-out split |
| `median_baseline_mae` | Error if every order received the training median |
| `mae_improvement_minutes` | Baseline MAE minus model MAE. Positive values favor the model. |
| `test_r2` | Fraction of test variance explained relative to the test mean |
| `mean_cv_score` | Five-fold MAE on preprocessed training features |

Report the run ID, dataset revision and split alongside any score. Cross-validation here uses an already-fitted preprocessor. For model selection, fit preprocessing inside each fold. A time-based holdout would better test performance on future orders.

## Serve a registered model

Install [serving dependencies](requirements-dockers.txt) in a clean Python 3.12 environment. Supply `run_information.json`, the matching `models/preprocessor.joblib` and access to the Production model. Use only trusted artifacts. Set `DAGSHUB_USER_TOKEN` privately if authentication is required.

```bash
python -m pip install -r requirements-dockers.txt
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open [the interactive API](http://127.0.0.1:8000/docs) and use the example order from the tests. `POST /predict` returns a numeric estimate in minutes. Invalid fields or rows discarded by cleaning return HTTP 422. The root route checks process availability only.

The feature logic treats coordinates as absolute values and excludes distances of 25 km or more. Validate those assumptions before applying this model to other regions.

Project structure adapted from [Cookiecutter Data Science](https://github.com/drivendataorg/cookiecutter-data-science).

## License

The original project README specifies MIT. The [license file](LICENSE) is empty, so confirm the license text with the author before reuse.
