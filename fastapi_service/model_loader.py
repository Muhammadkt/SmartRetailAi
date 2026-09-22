"""from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel

spark = (
    SparkSession.builder
    .appName("SmartRetailAI")
    .master("local[*]")
    .getOrCreate()
)

def load_model():
    return PipelineModel.load("models/RandomForest")"""
from pyspark.ml import PipelineModel

_model = None

def load_model():

    global _model

    if _model is None:

        _model = PipelineModel.load(
            "models/RandomForest"
        )

    return _model