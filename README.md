# Smart Retail AI — End-to-End Intelligent Retail Analytics Platform

An end-to-end AI and data science platform for retail analytics: sales forecasting, demand prediction, customer analytics, recommendations, and inventory optimization — built as a complete production system, not a notebook collection.

# SmartRetailAi

Smart Retail AI dashboard built with Streamlit, machine learning, deep learning, and reinforcement learning.

## Dashboard Preview

<p align="center">
  <img src="screenshort/1.png" width="48%" alt="Dashboard Preview 1" />
  <img src="screenshort/2.png" width="48%" alt="Dashboard Preview 2" />
</p>

<p align="center">
  <img src="screenshort/3.png" width="48%" alt="Dashboard Preview 3" />
  <img src="screenshort/4.png" width="48%" alt="Dashboard Preview 4" />
</p>

<p align="center">
  <img src="screenshort/5.png" width="97%" alt="Dashboard Preview 5" />
</p>



## What this project demonstrates

A complete machine learning lifecycle — from raw data to a deployed, monitored, containerized application — combining data engineering, classical ML, deep learning, reinforcement learning, model serving, experiment tracking, and Kubernetes deployment in one cohesive system.

```
Raw Data → PySpark ETL → Feature Engineering → ML/DL/RL Models → MLflow Tracking
        → FastAPI Model Serving → Streamlit Dashboard → Docker → Kubernetes
```

## Key capabilities

- Retail data processing and feature engineering using PySpark
- Sales and demand prediction using classical ML (Linear Regression, Random Forest)
- Deep learning demand forecasting using an LSTM model (PyTorch)
- Reinforcement learning for inventory optimization (Q-Learning, DQN, PPO via Stable-Baselines3)
- Experiment tracking and model versioning with MLflow
- Production-oriented model serving via a FastAPI microservice
- Interactive Streamlit dashboards for business and model monitoring
- Containerized with Docker, deployable to Kubernetes
- Automated tests for core pipeline and API components
- Modular, testable project architecture

## Tech stack

| Layer | Technology |
|---|---|
| Data engineering | PySpark, Pandas |
| Classical ML | scikit-learn (Linear Regression, Random Forest) |
| Deep learning | PyTorch (LSTM) |
| Reinforcement learning | Stable-Baselines3 (PPO), Gym, custom Q-Learning/DQN agents |
| Forecasting | Prophet |
| Experiment tracking | MLflow |
| Model serving | FastAPI |
| Dashboard | Streamlit, Plotly |
| Containerization | Docker, Docker Compose |
| Orchestration | Kubernetes |
| Testing | pytest |
| Synthetic data | Faker |

## Project structure

```
smart_retail_ai/
├── data_generation/       # Synthetic retail data generation (Faker)
├── pyspark_etl/           # PySpark data cleaning & feature engineering pipeline
├── ml_models/              # Classical ML training, evaluation, model saving
├── deep_learning/          # LSTM-based demand forecasting
├── reinforcement_learning/ # Q-Learning, DQN, PPO inventory optimization agents
├── mlflow_tracking/        # MLflow experiment tracking configuration & logging utilities
├── fastapi_service/        # FastAPI microservice exposing trained models as REST endpoints
├── dashboard/               # Streamlit dashboard application
├── k8s/                     # Kubernetes manifests (deployments, services) for containerized deployment
├── tests/                   # Automated tests (pytest) for pipeline and API components
├── models/                  # Saved trained model artifacts
├── notebooks/                # Exploratory analysis
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```



## Setup

```bash
git clone https://github.com/Muhammadkt/SmartRetailAi.git
cd SmartRetailAi
cp .env.example .env   # fill in your local config — never commit the real .env
pip install -r requirements.txt
```

## Generate synthetic data

```bash
python data_generation/generate_retail_data.py
```

## Run the PySpark ETL pipeline

```bash
python pyspark_etl/run_pipeline.py
```

## Train models

```bash
python ml_models/run_ml_pipeline.py         # Classical ML
python deep_learning/train.py               # LSTM demand forecasting
python reinforcement_learning/train_ppo.py  # RL inventory optimization
```

## Track experiments with MLflow

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Open `http://localhost:5000` to view logged runs, metrics, and model versions.

## Serve models via FastAPI

```bash
uvicorn fastapi_service.main:app --reload --host 0.0.0.0 --port 8000
```
API docs available at `http://localhost:8000/docs`.

## Run the dashboard

```bash
streamlit run dashboard/app.py
```

## Run with Docker Compose

```bash
docker-compose up --build
```

## Deploy to Kubernetes

```bash
kubectl apply -f k8s/
```

## Run tests

```bash
pytest
```

## Business use cases

Demand forecasting, sales prediction, inventory planning, promotion analysis, customer churn, recommendations, and intelligent inventory optimization.

## Notes on honest evaluation

Model metrics are reported from held-out evaluation splits and tracked via MLflow for full reproducibility. Limitations and known caveats for each model are documented at the module level rather than presented as production-benchmarked figures.

## License

MIT — see [LICENSE](LICENSE)