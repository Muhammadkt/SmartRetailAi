from pyspark.sql import SparkSession

spark = SparkSession.builder \
    .master("local[*]") \
    .appName("TestSpark") \
    .getOrCreate()

print("Spark Version:", spark.version)

df = spark.range(10)
df.show()

spark.stop()