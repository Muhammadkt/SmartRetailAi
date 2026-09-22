from pyspark.sql.functions import (
    year,month,dayofweek,avg,sum

)
from pyspark.sql.window import Window

def add_features(df):
    # Extract date features
    df =(

        df
        .withColumn("year", year("date"))
        .withColumn("month", month("date"))
        .withColumn("day_of_week", dayofweek("date"))
        )
    window_spec =(
        Window
        .partitionBy("store_id","product_id")
        .orderBy("date")
        .rowsBetween(-7,0)
        )
    df=df.withColumn(
        "rolling_avg_sales_7d",
        avg("sales").over(window_spec)
    )
    return df
