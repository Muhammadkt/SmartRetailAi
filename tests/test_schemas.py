"""from fastapi_service.schemas import DemandRequest


def test_demand_request():
    req = DemandRequest(
        price=100.5,
        promotion=1,
        month=6
    )

    assert req.price == 100.5
    assert req.promotion == 1
    assert req.month == 6"""
from fastapi_service.schemas import DemandRequest

def test_demand_request():

    req = DemandRequest(
        store_id="S001",
        product_id="P101",
        price=100.5,
        promotion=1,
        month=6,
        day_of_week=3,
        rolling_avg_sales_7d=500.0
    )

    assert req.price == 100.5
    assert req.store_id == "S001"