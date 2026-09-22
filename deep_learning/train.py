import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from data2_prep import prepare_lstm_data
from lstm_model import LSTMDemandModel

def train():
    X, y, scaler = prepare_lstm_data(
        "data/processed/retail_features"
    )

    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.float32)

    dataset = TensorDataset(X, y)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    model = LSTMDemandModel()
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(20):
        for xb, yb in loader:
            preds = model(xb)
            loss = criterion(preds, yb)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

    torch.save(model.state_dict(), "deep_learning/lstm_demand.pt")
    print("LSTM model saved")

if __name__ == "__main__":
    train()
