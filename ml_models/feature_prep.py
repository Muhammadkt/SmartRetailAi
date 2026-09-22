from pyspark.ml.feature import (
    VectorAssembler,
    StringIndexer
)

def prepare_features(df):
    categorical_cols = ["store_id","product_id",]
    numeric_cols = [
        "price",
        "promotion",
        "month",
        "day_of_week",
        "rolling_avg_sales_7d"
    ]
    indexers = [
        StringIndexer(
            inputCol=col,
            outputCol=f"{col}_idx",
            handleInvalid="keep"
        )
        for col in categorical_cols
    ]
    assembler = VectorAssembler(
        inputCols=[f"{c}_idx" for c in categorical_cols] + numeric_cols,
        outputCol="features"
    )
    return indexers, assembler

