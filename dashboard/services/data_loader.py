#import numpy as np
#import pandas as pd
#import glob
#csv_files = glob.glob("data/processed/retail_features/*.csv")

#def load_sales_data():

    #return pd.concat([pd.read_csv(f) for f in csv_files])
    

#def load_customer_data():
   # return pd.read_csv("../data/customers.csv")

#def load_processed_data():
    #return pd.read_parquet("../data/processed_data.parquet")

# dashboard/services/data_loader.py
import pandas as pd
import numpy as np
from pathlib import Path

def load_sales_data():
    """Load sales data for visualization"""
    
    # Try to load from processed data
    data_paths = [
        "data/processed/retail_features",
        "../data/processed/retail_features",
    ]
    
    for path in data_paths:
        if Path(path).exists():
            try:
                from pyspark.sql import SparkSession
                spark = SparkSession.builder.getOrCreate()
                df = spark.read.parquet(path).limit(1000).toPandas()
                return df[['date', 'demand', 'category']] if 'category' in df.columns else df
            except:
                pass
    
    # Fallback to sample data
    return create_sample_sales_data()

def create_sample_sales_data():
    """Create sample sales data for demo"""
    np.random.seed(42)
    dates = pd.date_range('2023-01-01', periods=365, freq='D')
    
    df = pd.DataFrame({
        'date': dates,
        'demand': np.random.randint(50, 500, 365),
        'category': np.random.choice(['Electronics', 'Clothing', 'Food', 'Home'], 365)
    })
    return df

def load_processed_data():
    """Load fully processed data with features"""
    
    data_paths = [
        "data/processed/retail_features",
        "../data/processed/retail_features",
    ]
    
    for path in data_paths:
        if Path(path).exists():
            try:
                from pyspark.sql import SparkSession
                spark = SparkSession.builder.getOrCreate()
                df = spark.read.parquet(path).limit(1000).toPandas()
                return df
            except:
                pass
    
    # Create sample processed data
    return create_sample_processed_data()

def create_sample_processed_data():
    """Create sample processed data with features"""
    np.random.seed(42)
    n = 500
    dates = pd.date_range('2023-01-01', periods=n, freq='D')
    
    df = pd.DataFrame({
        'date': dates,
        'day_of_week': dates.dayofweek,
        'month': dates.month,
        'day': dates.day,
        'quarter': dates.quarter,
        'is_weekend': (dates.dayofweek >= 5).astype(int),
        'category': np.random.choice(['Electronics', 'Clothing', 'Food', 'Home'], n),
        'price': np.random.uniform(10, 500, n),
        'advertising_spend': np.random.uniform(100, 5000, n),
        'demand': np.random.randint(50, 1000, n)
    })
    
    # Encode category
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    df['category_encoded'] = le.fit_transform(df['category'])
    
    return df