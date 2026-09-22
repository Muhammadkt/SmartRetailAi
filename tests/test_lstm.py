import torch

from deep_learning.lstm_model import LSTMDemandModel

def test_lstm_forward_pass():

    model = LSTMDemandModel()

    x = torch.randn(
        32,
        30,
        1
    )

    output = model(x)

    assert output.shape[0] == 32