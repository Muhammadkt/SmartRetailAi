from dashboard.services.data_loader import load_sales_data

def test_loader():
    df = load_sales_data()

    assert df is not None