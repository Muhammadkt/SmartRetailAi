"""from fastapi.testclient import TestClient

from fastapi_service.main import app

client = TestClient(app)

def test_home():

    response = client.get("/")

    assert response.status_code == 200"""

from unittest import result

from fastapi.testclient import TestClient

from fastapi_service.main import app

client = TestClient(app)


def test_root():

    response = client.get("/")

    assert response.status_code == 200

    assert response.json() == {
        "message": "Smart Retail AI Running"
    }


def test_prediction():

   """ payload = {
        "price": 150,
        "promotion": 1,
        "month": 7
    }"""
   payload = {
    "store_id":"S001",
    "product_id":"P101",
    "price":150,
    "promotion":1,
    "month":7,
    "day_of_week":3,
    "rolling_avg_sales_7d":500
    }

   response = client.post(
        "/predict",
        json=payload
    )

   assert response.status_code == 200

   result = response.json()
   print(response.json())

   """assert result["predicted_sales"] == 500"""
   assert "predicted_sales" in result
   assert isinstance(result["predicted_sales"], (int, float))
   assert result["predicted_sales"] >= 0