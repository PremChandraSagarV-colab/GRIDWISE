import numpy as np
import pandas as pd
from datetime import datetime, timedelta

def generate_smart_meter_data(
    start_date="2025-01-01", 
    days=365, 
    seed=42
):
    np.random.seed(seed)
    date_range = pd.date_range(start=start_date, periods=days * 24, freq="h")
    
    zones = {
        "Hostel_A": {"base": 25, "peak": 50, "noise": 3.0},
        "Hostel_B": {"base": 30, "peak": 55, "noise": 3.5},
        "Academic_Block": {"base": 15, "peak": 85, "noise": 4.0},
        "Library": {"base": 10, "peak": 40, "noise": 2.0}
    }
    
    records = []
    
    for dt in date_range:
        hour = dt.hour
        day_of_week = dt.dayofweek
        is_weekend = day_of_week >= 5
        
        for zone, params in zones.items():
            # Standard daily load curves
            if "Hostel" in zone:
                
                time_factor = (
                    np.sin((hour - 7) * np.pi / 6) ** 2 if 6 <= hour <= 10 else
                    np.sin((hour - 18) * np.pi / 6) ** 2 if 17 <= hour <= 23 else 0.2
                )
                if is_weekend:
                    time_factor *= 1.2  
            else:
                
                time_factor = (
                    np.sin((hour - 8) * np.pi / 11) ** 2 if 8 <= hour <= 19 else 0.05
                )
                if is_weekend:
                    time_factor *= 0.1  # Closed/low usage on weekends
            
            # Baseline load calculation
            load = params["base"] + (params["peak"] - params["base"]) * time_factor
            load += np.random.normal(0, params["noise"])
            load = max(load, params["base"] * 0.5)  # Physical floor
            
            records.append({
                "timestamp": dt,
                "zone": zone,
                "consumption_kwh": round(load, 2),
                "is_anomaly": 0,
                "anomaly_type": "Normal"
            })
            
    df = pd.DataFrame(records)
    
    # --- Inject Synthetic Anomalies for Detection Model Ground Truth ---
    df = inject_anomalies(df)
    
    return df

def inject_anomalies(df):
    df = df.copy()
    
    # 1. Anomaly Type 1: Overnight AC / Equipment left ON in Academic Block
    mask_ac = (
        (df["zone"] == "Academic_Block") & 
        (df["timestamp"].dt.hour >= 0) & 
        (df["timestamp"].dt.hour <= 5) & 
        (df["timestamp"].dt.month == 5)  # May overnight spike
    )
    df.loc[mask_ac, "consumption_kwh"] += np.random.uniform(35, 50, size=mask_ac.sum())
    df.loc[mask_ac, "is_anomaly"] = 1
    df.loc[mask_ac, "anomaly_type"] = "Overnight Waste"

    # 2. Anomaly Type 2: Sudden Power Spike / Fault in Hostel A
    mask_spike = (
        (df["zone"] == "Hostel_A") & 
        (df["timestamp"] >= "2025-03-15 14:00:00") & 
        (df["timestamp"] <= "2025-03-15 18:00:00")
    )
    df.loc[mask_spike, "consumption_kwh"] *= 2.2
    df.loc[mask_spike, "is_anomaly"] = 1
    df.loc[mask_spike, "anomaly_type"] = "Equipment Fault Spike"

    # 3. Anomaly Type 3: Baseline Drift / Inefficiency in Library
    mask_drift = (
        (df["zone"] == "Library") & 
        (df["timestamp"] >= "2025-08-01") & 
        (df["timestamp"] <= "2025-08-14")
    )
    df.loc[mask_drift, "consumption_kwh"] += 18.0
    df.loc[mask_drift, "is_anomaly"] = 1
    df.loc[mask_drift, "anomaly_type"] = "Baseline Drift"

    return df

if __name__ == "__main__":
    dataset = generate_smart_meter_data()
    dataset.to_csv("smart_meter_data.csv", index=False)
    print(f"Dataset generated successfully! Shape: {dataset.shape}")
    print(dataset["anomaly_type"].value_counts())