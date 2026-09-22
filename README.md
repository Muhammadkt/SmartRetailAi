# Smart Retail AI — End-to-End Intelligent Retail Analytics Platform

An end-to-end AI and data science platform for retail analytics: sales forecasting, demand prediction, customer analytics, recommendations, and inventory optimization.

## What this project demonstrates

A complete machine learning lifecycle — from raw data to a deployed, interactive application — combining data engineering, classical ML, deep learning, and reinforcement learning in one cohesive system rather than isolated notebooks.

```
Raw Data → PySpark ETL → Feature Engineering → ML/DL Models → Evaluation → Model Serving → Dashboard
```

## Key capabilities

- Retail data processing and feature engineering using PySpark
- Sales and demand prediction using classical ML (Linear Regression, Random Forest)
- Deep learning demand forecasting using an LSTM model (PyTorch)
- Reinforcement learning for inventory optimization (Q-Learning, DQN, PPO via Stable-Baselines3)
- Interactive Streamlit dashboards for business and model monitoring
- Modular, testable project architecture

## Tech stack

| Layer | Technology |
|---|---|
| Data engineering | PySpark, Pandas |
| Classical ML | scikit-learn (Linear Regression, Random Forest) |
| Deep learning | PyTorch (LSTM) |
| Reinforcement learning | Stable-Baselines3 (PPO), Gym, custom Q-Learning/DQN agents |
| Forecasting | Prophet |
| Dashboard | Streamlit, Plotly |
| Synthetic data | Faker |

## Project structure

```
smart_retail_ai/
├── data_generation/      # Synthetic retail data generation (Faker)
├── pyspark_etl/          # PySpark data cleaning & feature engineering pipeline
├── ml_models/            # Classical ML training, evaluation, model saving
├── deep_learning/        # LSTM-based demand forecasting
├── reinforcement_learning/  # Q-Learning, DQN, PPO inventory optimization agents
├── dashboard/            # Streamlit dashboard application
├── models/               # Saved trained model artifacts
└── notebooks/            # Exploratory analysis
```

## Setup

```bash
git clone https://github.com/<your-username>/smart-retail-ai.git
cd smart-retail-ai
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
python ml_models/run_ml_pipeline.py       # Classical ML
python deep_learning/train.py             # LSTM demand forecasting
python reinforcement_learning/train_ppo.py  # RL inventory optimization
```

## Run the dashboard

```bash
streamlit run dashboard/app.py
```

## Business use cases

Demand forecasting, sales prediction, inventory planning, promotion analysis, customer churn, recommendations, and intelligent inventory optimization.

## Notes on honest evaluation

Model metrics are reported from held-out evaluation splits. Limitations and known caveats for each model are documented in the module-level notes below rather than presented as production-benchmarked figures.

## License

MIT