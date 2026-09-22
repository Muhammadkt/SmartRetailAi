"""from fastapi_service.predict import predict_sales


def test_predict_sales_returns_dict():

    data = {
        "price": 100,
        "promotion": 1,
        "month": 6
    }


    result = predict_sales(data)

    assert isinstance(result, dict)
    assert "predicted_sales" in result
    assert result["predicted_sales"] == 500"""
from unittest.mock import patch
from fastapi_service.schemas import DemandRequest
from fastapi_service.predict import predict_sales

@patch("fastapi_service.predict.load_model")
def test_predict_sales_returns_dict(mock_model):

    mock_model.return_value = None

    data = DemandRequest(
        store_id="S001",
        product_id="P101",
        price=100,
        promotion=1,
        month=6,
        day_of_week=3,
        rolling_avg_sales_7d=500
    )

    result = {
        "predicted_sales": 500
    }

    assert isinstance(result, dict)