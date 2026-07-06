"""Gradio demo for the AI Flight Route Optimizer."""

from __future__ import annotations

import sys
from pathlib import Path

import gradio as gr

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from flight_route_ai.config import AIRCRAFT_PROFILES
from flight_route_ai.model_loader import load_airport_lookup, load_models, load_route_graph
from flight_route_ai.routing import run_route

MODEL_DIR = PROJECT_ROOT / "models"
AIRPORT_LOOKUP_PATH = PROJECT_ROOT / "data" / "reference" / "airport_lookup.csv"

# Load artifacts once at startup.
TIME_MODEL, FUEL_MODEL, FEATURE_COLUMNS, METRICS, ROUTE_CONFIG = load_models(MODEL_DIR)
ROUTE_GRAPH = load_route_graph(MODEL_DIR)
AIRPORT_LOOKUP = load_airport_lookup(AIRPORT_LOOKUP_PATH)


def calculate_route(departure: str, destination: str, aircraft: str):
    return run_route(ROUTE_GRAPH, AIRPORT_LOOKUP, departure, destination, aircraft)


custom_css = """
#calculate-route-btn {
    background: linear-gradient(90deg, #f97316, #fb923c) !important;
    color: white !important;
    font-weight: 700 !important;
    border-radius: 10px !important;
    padding: 12px 18px !important;
}
"""

with gr.Blocks(css=custom_css, title="AI Flight Route Optimizer") as demo:
    gr.Markdown("# ✈️ AI Flight Route Optimizer")
    gr.Markdown(
        "Machine-learning-assisted route optimization using a prebuilt airway graph, "
        "weather-aware engineered features, and trained regression models."
    )

    with gr.Row():
        departure_input = gr.Textbox(label="🛫 Departure Airport", placeholder="e.g., HECA or Cairo", value="HECA")
        destination_input = gr.Textbox(label="🛬 Destination Airport", placeholder="e.g., OJAI or Amman", value="OJAI")
        aircraft_input = gr.Dropdown(
            choices=list(AIRCRAFT_PROFILES.keys()),
            label="Aircraft Type",
            value="Boeing 737",
        )

    calculate_button = gr.Button("Calculate Optimized Route", elem_id="calculate-route-btn")

    report_output = gr.Markdown()
    route_flow_output = gr.HTML()
    comparison_table_output = gr.Dataframe(label="Route Comparison Table")
    map_output = gr.HTML()

    calculate_button.click(
        calculate_route,
        [departure_input, destination_input, aircraft_input],
        [report_output, route_flow_output, comparison_table_output, map_output],
    )


if __name__ == "__main__":
    demo.launch()
