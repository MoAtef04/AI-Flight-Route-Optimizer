"""Load trained models and routing artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_models(model_dir: str | Path = "models"):
    """Load the trained time model, fuel-proxy model, and feature order."""
    model_dir = Path(model_dir)
    time_model = joblib.load(model_dir / "best_time_model.joblib")
    fuel_model = joblib.load(model_dir / "best_fuel_proxy_model.joblib")
    feature_columns = load_json(model_dir / "feature_columns.json")
    metrics = load_json(model_dir / "model_metrics.json")
    route_config = load_json(model_dir / "route_config.json")
    return time_model, fuel_model, feature_columns, metrics, route_config


def load_route_graph(model_dir: str | Path = "models"):
    """Load the prebuilt NetworkX airway graph."""
    return joblib.load(Path(model_dir) / "route_graph.joblib")


def load_airport_lookup(path: str | Path = "data/reference/airport_lookup.csv") -> pd.DataFrame:
    """Load airport lookup table used by the Gradio demo."""
    return pd.read_csv(path)
