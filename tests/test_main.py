from fastapi.testclient import TestClient

from fastapi_service.main import app

client = TestClient(app)


def test_home():

    response = client.get("/")

    assert response.status_code == 200

    assert response.json() == {
        "message": "Smart Retail AI Running"
    }


def test_predict_endpoint():

    """payload = {
        "price": 100,
        "promotion": 1,
        "month": 5
    }"""
    payload = {
    "store_id":"S001",
    "product_id":"P101",
    "price":100,
    "promotion":1,
    "month":5,
    "day_of_week":2,
    "rolling_avg_sales_7d":450
}

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 200

    data = response.json()
    print(response.json())

    assert "predicted_sales" in data

    """assert data["predicted_sales"] == 500"""
    assert "predicted_sales" in data
    assert isinstance(data["predicted_sales"], (int, float))
    assert data["predicted_sales"] >= 0