"""from pydantic import BaseModel

class DemandRequest(BaseModel):
    price: float
    promotion: int
    month: int"""
from pydantic import BaseModel

class DemandRequest(BaseModel):

    store_id: str

    product_id: str

    price: float

    promotion: int

    month: int

    day_of_week: int

    rolling_avg_sales_7d: float