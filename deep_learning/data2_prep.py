import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import os

def create_sequences(data, seq_length=7):
    """Convert time series data into sequences for LSTM"""
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i+seq_length])
        y.append(data[i+seq_length])
    return np.array(X), np.array(y)

def prepare_lstm_data(data_path, seq_length=30):
    """Main function to prepare data for LSTM training"""
    
    # Load your data - ADJUST THIS PATH TO YOUR ACTUAL DATA FILE
    file_path = os.path.join(data_path, "demand_data.csv")
    
    # Check if file exists
    if not os.path.exists(file_path):
        # Create sample data if file doesn't exist
        print(f"Data file not found at {file_path}")
        print("Creating sample data for testing...")
        
        # Generate sample demand data
        dates = pd.date_range(start='2023-01-01', periods=1000, freq='D')
        demand = np.random.normal(100, 20, 1000) + \
                 np.sin(np.arange(1000) * 2 * np.pi / 30) * 30  # Add seasonality
        
        data_df = pd.DataFrame({'date': dates, 'demand': demand})
        data_df.to_csv(file_path, index=False)
        print(f"Sample data created at {file_path}")
    
    # Load the data
    df = pd.read_csv(file_path)
    
    # Assume your target column is 'demand' - change this to match your data
    target_column = 'demand' if 'demand' in df.columns else df.columns[0]
    values = df[target_column].values.reshape(-1, 1)
    
    # Normalize the data
    scaler = MinMaxScaler()
    scaled_values = scaler.fit_transform(values)
    
    # Create sequences
    X, y = create_sequences(scaled_values.flatten(), seq_length)
    
    # Reshape X for LSTM (samples, timesteps, features)
    X = X.reshape(X.shape[0], X.shape[1], 1)
    y = y.reshape(-1, 1)
    
    return X, y, scaler

# Only run this code if the script is executed directly
if __name__ == "__main__":
    # This code only runs when you execute data_prep.py directly
    # NOT when it's imported by train.py
    
    # Create sample data for testing
    sample_data = np.random.randn(100, 1)
    X, y = create_sequences(sample_data, seq_length=7)
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")
    print("Data preparation test successful!")