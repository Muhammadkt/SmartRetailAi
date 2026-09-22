from pyspark.sql.functions import col
def clean_data(df):
    # Example cleaning steps
    df=(
        df
        .withColumn("sales", col("sales").cast("int"))
        .withColumn("price", col("price").cast("double"))
        .withColumn("promotion", col("promotion").cast("int"))  # Convert quantity to integer
    )
    return df
