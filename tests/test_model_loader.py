"""from unittest.mock import patch

from fastapi_service.model_loader import load_model


@patch("fastapi_service.model_loader.PipelineModel.load")
def test_load_model(mock_load):

    mock_load.return_value = "mock_model"

    model = load_model()

    assert model == "mock_model"

    mock_load.assert_called_once_with(
        "models/RandomForest"
    )"""



"""from unittest.mock import patch
import fastapi_service.model_loader as model_loader


@patch("fastapi_service.model_loader.PipelineModel.load")
def test_load_model(mock_load):

    # Reset cached model
    model_loader._model = None

    mock_load.return_value = "mock_model"

    model = model_loader.load_model()

    assert model == "mock_model"

    mock_load.assert_called_once_with(
        "models/RandomForest"
    )"""
from unittest.mock import patch
import fastapi_service.model_loader as model_loader


@patch("fastapi_service.model_loader.PipelineModel.load")
def test_load_model(mock_load):

    model_loader._model = None

    mock_load.return_value = "mock_model"

    model1 = model_loader.load_model()
    model2 = model_loader.load_model()

    assert model1 == "mock_model"
    assert model2 == "mock_model"

    # Because cache is used
    mock_load.assert_called_once_with(
        "models/RandomForest"
    )