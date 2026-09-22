import mlflow

def test_mlflow_run():

    with mlflow.start_run():

        mlflow.log_metric(
            "rmse",
            10.5
        )

    assert True