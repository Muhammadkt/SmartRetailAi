from pyspark.ml.regression import (
    LinearRegression,
    RandomForestRegressor
)
from pyspark.ml import Pipeline

def train_models(df, indexers, assembler):
    train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)

    lr = LinearRegression(
        featuresCol="features",
        labelCol="sales"
    )

    rf = RandomForestRegressor(
        featuresCol="features",
        labelCol="sales",
        numTrees=50,
        maxDepth=10
    )

    pipelines = {
        "LinearRegression": Pipeline(stages=indexers + [assembler, lr]),
        "RandomForest": Pipeline(stages=indexers + [assembler, rf])
    }

    models = {}
    for name, pipeline in pipelines.items():
        models[name] = pipeline.fit(train_df)

    return models, test_df
