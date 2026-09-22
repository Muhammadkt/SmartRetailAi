"""from fastapi_service.model_loader import load_model

def predict_sales(data):

    model = load_model()

    # prediction code here

    return {
        "predicted_sales": 500
    }"""
from pyspark.sql import SparkSession

from fastapi_service.model_loader import load_model

spark = (
    SparkSession.builder
    .appName("Prediction")
    .master("local[*]")
    .getOrCreate()
)

def predict_sales(data):

    model = load_model()

    input_data = [(
        data.store_id,
        data.product_id,
        data.price,
        data.promotion,
        data.month,
        data.day_of_week,
        data.rolling_avg_sales_7d
    )]

    df = spark.createDataFrame(
        input_data,
        [
            "store_id",
            "product_id",
            "price",
            "promotion",
            "month",
            "day_of_week",
            "rolling_avg_sales_7d"
        ]
    )

    prediction_df = model.transform(df)

    prediction = (
        prediction_df
        .select("prediction")
        .first()[0]
    )

    return {
        "predicted_sales": round(
            float(prediction),
            2
        )
    }