"""Read-only public live grid data from India's National Power Portal."""

from __future__ import annotations

import requests
import pandas as pd

NPP_BASE = "https://npp.gov.in/dashBoard"
NPP_DASHBOARD_URL = f"{NPP_BASE}/gc-map-dashboard-meritchart"
NPP_DEMAND_URL = f"{NPP_BASE}/demandmet1chartdata"
NPP_GENERATION_URL = f"{NPP_BASE}/demandmet2chartdata"
KARNATAKA_DEMAND_URL = "https://api.energymap.in/api/v1/states/karnataka/demand-15min?hours=24"


def _read_feed(url: str) -> pd.DataFrame:
    response = requests.get(
        url,
        headers={"User-Agent": "GridWise-EL-demo/1.0"},
        timeout=12,
    )
    response.raise_for_status()
    frame = pd.DataFrame(response.json())
    required = {"updated_on", "name_of_data", "value_of_data"}
    if not required.issubset(frame.columns):
        raise ValueError("The National Power Portal returned an unexpected data format.")
    frame["timestamp"] = pd.to_datetime(
        pd.to_numeric(frame["updated_on"], errors="coerce"),
        unit="ms",
        utc=True,
        errors="coerce",
    ).dt.tz_convert("Asia/Kolkata")
    frame["value_mw"] = pd.to_numeric(frame["value_of_data"], errors="coerce")
    frame["name_of_data"] = frame["name_of_data"].astype(str).str.strip()
    frame = frame.dropna(subset=["timestamp", "value_mw"])
    frame = frame[frame["value_mw"] >= 0]
    return frame.sort_values("timestamp").reset_index(drop=True)


def get_live_grid_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return national demand met and generation readings in MW."""
    demand = _read_feed(NPP_DEMAND_URL)
    generation = _read_feed(NPP_GENERATION_URL)
    if demand.empty or generation.empty:
        raise ValueError("The National Power Portal did not return current readings.")
    return demand, generation


def get_live_karnataka_demand() -> pd.DataFrame:
    """Return measured 15-minute Karnataka grid demand; never treat estimates as readings."""
    response = requests.get(
        KARNATAKA_DEMAND_URL,
        headers={"User-Agent": "GridWise-EL-demo/1.0"},
        timeout=12,
    )
    response.raise_for_status()
    payload = response.json()
    blocks = payload.get("blocks", [])
    frame = pd.DataFrame(blocks)
    required = {"block_start_ist", "demand_mw", "kind", "source", "tier"}
    if not required.issubset(frame.columns):
        raise ValueError("The Karnataka grid feed returned an unexpected data format.")
    frame["timestamp"] = pd.to_datetime(frame["block_start_ist"], errors="coerce")
    frame["demand_mw"] = pd.to_numeric(frame["demand_mw"], errors="coerce")
    # Estimated gaps are useful for analysis, but the live display says measured data only.
    frame = frame[(frame["kind"] == "actual") & frame["timestamp"].notna()]
    frame = frame.dropna(subset=["demand_mw"])
    frame = frame[frame["demand_mw"] >= 0].sort_values("timestamp").reset_index(drop=True)
    if frame.empty:
        raise ValueError("No measured Karnataka grid readings are currently available.")
    frame.attrs["generated_at"] = payload.get("generated_at")
    frame.attrs["coverage"] = payload.get("summary", {}).get("actual_share")
    return frame


def read_iblend_csv(file_bytes: bytes) -> pd.DataFrame:
    """Read one official I-BLEND energy CSV (six columns, Unix seconds)."""
    from io import BytesIO

    raw = pd.read_csv(BytesIO(file_bytes), header=None)
    if raw.shape[1] < 2:
        raise ValueError("Expected a timestamp column and a power column.")
    # I-BLEND's published order: Unix timestamp, watts, current, voltage,
    # frequency, and power factor. Header rows naturally coerce to NaN.
    names = ["unix_seconds", "power_w", "current_a", "voltage_v", "frequency_hz", "power_factor"]
    raw = raw.iloc[:, :len(names)].copy()
    raw.columns = names[:raw.shape[1]]
    raw["unix_seconds"] = pd.to_numeric(raw["unix_seconds"], errors="coerce")
    raw["power_w"] = pd.to_numeric(raw["power_w"], errors="coerce")
    raw = raw.dropna(subset=["unix_seconds", "power_w"])
    raw["timestamp"] = pd.to_datetime(raw["unix_seconds"], unit="s", utc=True, errors="coerce").dt.tz_convert("Asia/Kolkata")
    raw["power_kw"] = raw["power_w"] / 1000
    raw = raw.dropna(subset=["timestamp"])
    if raw.empty:
        raise ValueError("No valid Unix timestamp and power readings were found.")
    return raw.sort_values("timestamp").reset_index(drop=True)
