import pandas as pd

def test_sales_positive():

    df = pd.DataFrame({
        "sales": [100, 200, 300]
    })

    assert (df["sales"] >= 0).all()