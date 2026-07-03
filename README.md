Swiggy-Delivery-Time-Prediction
==============================

Builld ml project that predicts food delivery time in minutes.

Project Organization
# 🛵 Swiggy Delivery Time Prediction

An end-to-end Machine Learning pipeline that predicts food delivery time (in minutes) based on delivery partner details, vehicle type, weather conditions, traffic, and restaurant-to-customer distance.

This project follows real-world **MLOps practices** — from data cleaning and experimentation to CI-tested, production-ready deployment.

---

## 📌 Business Problem

In the competitive food delivery market, accurate delivery time predictions (ETAs) are critical for:

- **Customer Satisfaction** – Reliable ETAs reduce wait-time uncertainty and build trust.
- **Operational Efficiency** – Better route planning and driver allocation.
- **Cost Optimization** – Reduced fuel costs, fewer delay-related compensations, and lower customer support load.
- **Strategic Planning** – Identifying demand peaks and high-traffic zones for smarter resource allocation.

**Goal:** Build a regression model that accurately predicts delivery time from order placement to delivery completion.

---

## 🔄 Project Workflow

```
swiggy.csv → Data Cleaning → swiggy_cleaned.csv → Train/Test Split
      → Preprocessing → Model Training → Evaluation
      → Model Registry → FastAPI → CI/CD (GitHub Actions)
```

1. **Data Cleaning** – Handling missing values, inconsistent formats, and outliers in raw delivery data.
2. **Exploratory Data Analysis (EDA)** – Understanding relationships between distance, weather, traffic, and delivery time.
3. **Imputation & Baseline Model** – Systematic missing value handling and a baseline benchmark model.
4. **Experimentation** – Multiple models trained and tuned (Random Forest, LightGBM), combined into a Stacking Regressor with Linear Regression as the meta-model.
5. **Experiment Tracking** – All runs logged with **MLflow**, hosted on **DagsHub**, tracking MAE, R², cross-validation scores, model signatures, and input examples.
6. **DVC Pipeline** – Reproducible, versioned pipeline (data → preprocessing → training → evaluation → registry) with remote storage on **AWS S3**.
7. **Model Registry** – Models promoted from *staging* to *production* based on MAE performance thresholds.
8. **Deployment** – Real-time predictions served via a **FastAPI** service.
9. **CI/CD** – Automated model testing and promotion pipeline using **GitHub Actions**; models are validated against a max error threshold before being promoted to production.

---

## 🏗️ Project Architecture

```
Original Data → Cleaned Data → Train/Test Split
      ↓
Preprocessing (DVC tracked)
      ↓
Model Training → Evaluation (MAE, R², CV)
      ↓
Model Registry → Promote to Production
      ↓
FastAPI (Serving) → CI Testing (GitHub Actions)
```

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| Language | Python |
| Data Handling | Pandas, NumPy |
| Modeling | Scikit-learn, LightGBM |
| Experiment Tracking | MLflow, DagsHub |
| Pipeline & Versioning | DVC |
| Cloud Storage | AWS S3 |
| Deployment | FastAPI, Docker |
| CI/CD | GitHub Actions |

---

## 📂 Project Structure

```
├── data/                  # Raw and processed data (DVC tracked)
├── src/                   # Source code (cleaning, preprocessing, training, evaluation)
├── models/                # Trained model artifacts
├── app.py                 # FastAPI application for serving predictions
├── dvc.yaml                # DVC pipeline stages
├── dvc.lock                 # DVC pipeline lock file
├── params.yaml             # Model & pipeline configuration
├── requirements.txt         # Project dependencies
├── Dockerfile               # Containerization setup
├── .github/workflows/       # CI/CD pipeline (GitHub Actions)
├── tests/                  # Model & pipeline tests
└── README.md
```

---

## ⚙️ Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/saurav3k2/Swiggy-Delivery-Time-Prediction.git
cd Swiggy-Delivery-Time-Prediction
```

### 2. Create a virtual environment & install dependencies
```bash
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Pull data & models via DVC
```bash
dvc pull
```

### 4. Reproduce the pipeline
```bash
dvc repro
```

### 5. Run the FastAPI app locally
```bash
uvicorn app:app --reload
```

### 6. Run with Docker
```bash
docker build -t swiggy-delivery-time .
docker run -p 8000:8000 swiggy-delivery-time
```

---

## 📊 Model Evaluation

Models were evaluated using:
- **MAE (Mean Absolute Error)**
- **R² Score**
- **Cross-Validation Score**

The best-performing model (Stacking Regressor) was registered and promoted to production after passing the CI test suite's error-threshold validation.

---

## 🔁 CI/CD Pipeline

The GitHub Actions workflow automatically:
1. Loads the registered model.
2. Runs it against the test dataset.
3. Validates performance (MAE) against a maximum error threshold.
4. Promotes the model to **Production** if it passes, or fails the build if it doesn't.

---

## 🚀 Future Improvements

- Add a monitoring dashboard for live model performance tracking.
- Incorporate real-time traffic/weather APIs for live predictions.
- Expand hyperparameter tuning with automated search (Optuna).
- Add a lightweight frontend for demo purposes.

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome. Feel free to check the [issues page](https://github.com/saurav3k2/Swiggy-Delivery-Time-Prediction/issues).

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

<p><small>Project based on the <a target="_blank" href="https://drivendata.github.io/cookiecutter-data-science/">cookiecutter data science project template</a>. #cookiecutterdatascience</small></p>
