from pyspark.sql.functions import col
from spark_session import get_spark_session
def load_retail_data(spark, path):
    df=(
        spark.read
        .option("header", "true")
        .option("inferSchema", "true")
        .csv(path)
    )
    return df
