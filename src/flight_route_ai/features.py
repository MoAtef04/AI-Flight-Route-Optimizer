"""Feature engineering utilities extracted from the notebook."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import BASE_TRUE_AIRSPEED_KMH


def haversine_km(lat1, lon1, lat2, lon2):
    """Calculate great-circle distance in kilometers."""
    radius_km = 6371.0
    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return radius_km * c


def calculate_bearing(lat1, lon1, lat2, lon2):
    """Calculate route bearing in degrees."""
    lat1 = np.radians(lat1)
    lat2 = np.radians(lat2)
    diff_lon = np.radians(lon2 - lon1)
    x = np.sin(diff_lon) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(diff_lon)
    bearing = np.degrees(np.arctan2(x, y))
    return (bearing + 360) % 360


def normalize_series(series: pd.Series) -> pd.Series:
    """Normalize a numeric pandas Series into [0, 1]."""
    series = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0)
    min_value = float(series.min()) if len(series) else 0.0
    max_value = float(series.max()) if len(series) else 0.0
    if abs(max_value - min_value) < 1e-12:
        return pd.Series(0.0, index=series.index)
    return (series - min_value) / (max_value - min_value)


def calculate_segment_performance(distance_km, bearing_deg, wind_speed_kmh, wind_dir_deg):
    """Calculate wind components, effective speed, time, and fuel proxy for one segment."""
    distance_km = float(distance_km) if pd.notna(distance_km) else 0.0
    bearing_deg = float(bearing_deg) if pd.notna(bearing_deg) else 0.0
    wind_speed_kmh = float(wind_speed_kmh) if pd.notna(wind_speed_kmh) else 0.0
    wind_dir_deg = float(wind_dir_deg) if pd.notna(wind_dir_deg) else 0.0

    angle_diff = np.deg2rad(wind_dir_deg - bearing_deg)
    headwind_kmh = wind_speed_kmh * np.cos(angle_diff)
    crosswind_kmh = wind_speed_kmh * np.sin(angle_diff)

    effective_speed_kmh = max(BASE_TRUE_AIRSPEED_KMH - headwind_kmh, 100.0)
    time_hours = distance_km / effective_speed_kmh if effective_speed_kmh > 0 else 0.0
    fuel_proxy = distance_km * (1.0 + max(headwind_kmh, 0) / 120.0 + abs(crosswind_kmh) / 300.0)

    return headwind_kmh, crosswind_kmh, effective_speed_kmh, time_hours, fuel_proxy
