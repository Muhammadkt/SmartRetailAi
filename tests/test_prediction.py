import requests

payload = {
    "store_id": "S001",
    "product_id": "P101",
    "price": 120,
    "promotion": 1,
    "month": 7,
    "day_of_week": 3,
    "rolling_avg_sales_7d": 540
}

response = requests.post(
    "http://127.0.0.1:8000/predict",
    json=payload
)

print(response.json())