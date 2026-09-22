from pyspark.sql import SparkSession
import os

def get_spark_session():
    # Set these BEFORE creating the session
    os.environ['HADOOP_HOME'] = "C:/hadoop"
    sys_path = os.environ.get('PATH', '')
    if "C:/hadoop/bin" not in sys_path:
        os.environ['PATH'] = "C:/hadoop/bin" + os.pathsep + sys_path

    return SparkSession.builder \
        .appName("RetailAI") \
        .config("spark.driver.extraLibraryPath", "C:/hadoop/bin") \
        .config("spark.executor.extraLibraryPath", "C:/hadoop/bin") \
        .getOrCreate()
