import pandas as pd

def test_sales_column_exists():

    df = pd.DataFrame({
        "sales": [100, 200, 300]
    })

    assert "sales" in df.columns


def test_no_null_sales():

    df = pd.DataFrame({
        "sales": [100, 200, 300]
    })

    assert df["sales"].isnull().sum() == 0