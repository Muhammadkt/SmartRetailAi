import mlflow

with mlflow.start_run():

    mlflow.log_param(
        "model",
        "RandomForest"
    )

    mlflow.log_metric(
        "rmse",
        12.4
    )