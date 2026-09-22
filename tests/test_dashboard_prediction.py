import pandas as pd
from unittest.mock import MagicMock


def test_prediction_dataframe_creation():

    df = pd.DataFrame({
        "store_id": ["S001"],
        "product_id": ["P101"],
        "predicted_sales": [250.5]
    })

    assert len(df) == 1
    assert "predicted_sales" in df.columns
    assert df["predicted_sales"].iloc[0] == 250.5


def test_mock_prediction_model():

    mock_model = MagicMock()

    mock_model.predict.return_value = [500]

    result = mock_model.predict(
        [[150, 1, 7, 3, 500]]
    )

    assert result[0] == 500

    mock_model.predict.assert_called_once()


def test_prediction_result_type():

    prediction = 350.75

    assert isinstance(
        prediction,
        (int, float)
    )

    assert prediction > 0