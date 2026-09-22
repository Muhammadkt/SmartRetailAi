from pyspark.sql import SparkSession
from feature_prep import prepare_features
from train_models import train_models
from evaluate import evaluate_models
from save_model import save_best_model

def main():
    spark = SparkSession.builder.appName("MLPipeline").getOrCreate()

    df = spark.read.parquet(
        "data/processed/retail_features"
    )

    indexers, assembler = prepare_features(df)
    models, test_df = train_models(df, indexers, assembler)

    scores = evaluate_models(models, test_df)

    print("Model RMSE Scores:")
    for model, rmse in scores.items():
        print(model, rmse)

    best = save_best_model(models, scores)
    print(f"Best model saved: {best}")

    spark.stop()

if __name__ == "__main__":
    main()
