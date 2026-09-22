import pandas as pd
import numpy as np
from faker import Faker
from datetime import datetime, timedelta
import os

fake = Faker()

NUM_ROWS = 1000000

stores = [101, 102, 103, 104, 105]

products = [
    "P001",
    "P002",
    "P003",
    "P004",
    "P005",
    "P006",
    "P007",
    "P008"
]

start_date = datetime(2023, 1, 1)

data = []

for _ in range(NUM_ROWS):

    date = start_date + timedelta(
        days=np.random.randint(0, 730)
    )

    store_id = np.random.choice(stores)

    product_id = np.random.choice(products)

    sales = np.random.randint(1, 100)

    price = round(
        np.random.uniform(50, 500),
        2
    )

    promotion = np.random.choice(
        [0, 1],
        p=[0.7, 0.3]
    )

    # Add row to list
    data.append([
        date.strftime("%Y-%m-%d"),
        store_id,
        product_id,
        sales,
        price,
        promotion
    ])

# Create DataFrame AFTER loop
df = pd.DataFrame(
    data,
    columns=[
        "date",
        "store_id",
        "product_id",
        "sales",
        "price",
        "promotion"
    ]
)

# Create directory if needed
os.makedirs("data/raw", exist_ok=True)

# Save CSV
df.to_csv(
    "data/raw/retail_sales10m.csv",
    index=False
)

print(f"Generated {len(df)} rows")
print(df.head())