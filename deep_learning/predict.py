import torch
import numpy as np
from lstm_model import LSTMDemandModel

def forecast(last_sequence, scaler):
    model = LSTMDemandModel()
    model.load_state_dict(
        torch.load("deep_learning/lstm_demand.pt")
    )
    model.eval()

    seq = torch.tensor(
        last_sequence, dtype=torch.float32
    ).unsqueeze(0)

    with torch.no_grad():
        prediction = model(seq)

    return scaler.inverse_transform(
        prediction.numpy()
    )[0][0]
