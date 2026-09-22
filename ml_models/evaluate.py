from pyspark.ml.evaluation import RegressionEvaluator

def evaluate_models(models, test_df):
    evaluator = RegressionEvaluator(
        labelCol="sales",
        predictionCol="prediction",
        metricName="rmse"
    )

    results = {}
    for name, model in models.items():
        predictions = model.transform(test_df)
        rmse = evaluator.evaluate(predictions)
        results[name] = rmse

    return results
