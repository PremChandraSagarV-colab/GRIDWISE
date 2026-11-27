import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def preprocess_pipeline(file_path="smart_meter_data.csv"):
    df = pd.read_csv(file_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    
    # Sort and clean
    df = df.sort_values(["zone", "timestamp"]).reset_index(drop=True)
    
    # Time Feature Engineering
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["month"] = df["timestamp"].dt.month
    df["is_weekend"] = df["day_of_week"].apply(lambda x: 1 if x >= 5 else 0)
    
    # Cyclical Encoding for Neural Network / LSTM convergence
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12.0)
    
    # Lag Features (1h, 24h, 168h prior consumption)
    for lag in [1, 24, 168]:
        df[f"lag_{lag}h"] = df.groupby("zone")["consumption_kwh"].shift(lag)
        
    # Drop rows with NaNs caused by lagging
    df = df.dropna().reset_index(drop=True)
    
    return df

def create_lstm_sequences(df, zone_name, lookback=24, forecast_horizon=1):
    """
    Formats multi-zone data into (X, y) sliding window arrays for PyTorch/Keras LSTM
    """
    zone_df = df[df["zone"] == zone_name].copy()
    features = ["consumption_kwh", "hour_sin", "hour_cos", "is_weekend"]
    
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(zone_df[features])
    
    X, y = [], []
    for i in range(len(scaled_data) - lookback - forecast_horizon + 1):
        X.append(scaled_data[i : i + lookback])
        y.append(scaled_data[i + lookback : i + lookback + forecast_horizon, 0])
        
    return np.array(X), np.array(y), scaler

if __name__ == "__main__":
    clean_df = preprocess_pipeline()
    clean_df.to_csv("cleaned_meter_features.csv", index=False)
    print("Feature engineering complete!")
    
    # Test sequence generation for Hostel_A
    X, y, scaler = create_lstm_sequences(clean_df, zone_name="Hostel_A")
    print(f"LSTM Sequence Shape for Hostel_A -> X: {X.shape}, y: {y.shape}")