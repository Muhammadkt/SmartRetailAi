import os
import sys

# Change this to the path where you created the hadoop folder
#os.environ['HADOOP_HOME'] = "C:/hadoop"
#os.environ['PATH'] += os.pathsep + "C:/hadoop/bin"

from pyspark.sql import SparkSession


from spark_session import get_spark_session
from data_loader import load_retail_data
from data_cleaning import clean_data
from feature_engineering import add_features

def main():
    spark=get_spark_session()
    df=load_retail_data(spark,
                       'c:/Users/Hp/Desktop/MuhammadPersonel/2026 marh23 vadagara proje/projct/1s/smart_retail_ai/data/raw/retail_sales.csv'
    )
    df_clean=clean_data(df)
    df_features=add_features(df_clean)

    df_features.show(10)

    #df_features.write.mode("overwrite").parquet('c:/Users/Hp/Desktop/MuhammadPersonel/2026 marh23 vadagara proje/projct/1s/smart_retail_ai/data/processed/retail_features')
    df_features.write \
    .mode("overwrite") \
    .parquet(
        "data/processed/retail_features"
    )
    spark.stop()
if __name__=="__main__":
    main()



