"""Route calculation and Gradio-facing inference logic."""

from __future__ import annotations

from html import escape

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from .config import AIRCRAFT_PROFILES, EARTH_RADIUS_KM
from .visualization import build_route_map


def normalize_airport_code(value) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return str(value).strip().upper()


def build_graph_index(graph):
    """Build a BallTree index over graph node coordinates."""
    graph_nodes = []
    graph_coordinates = []
    for node, data in graph.nodes(data=True):
        position = data.get("pos")
        if position is not None and pd.notna(position[0]) and pd.notna(position[1]):
            graph_nodes.append(int(node))
            graph_coordinates.append([float(position[0]), float(position[1])])
    if not graph_nodes:
        raise ValueError("No graph nodes with coordinates were found.")
    graph_coordinates = np.array(graph_coordinates, dtype=float)
    graph_tree = BallTree(np.radians(graph_coordinates), metric="haversine")
    return graph_nodes, graph_tree


def find_airport_by_code(airport_lookup: pd.DataFrame, query: str):
    """Resolve exact ICAO/IATA first, then fallback to text search."""
    query = normalize_airport_code(query)
    if not query:
        return None

    for column in ["icao", "iata"]:
        if column in airport_lookup.columns:
            exact_match = airport_lookup[airport_lookup[column].astype(str).str.upper().eq(query)]
            if len(exact_match):
                return exact_match.iloc[0], "airport code"

    query_text = query.lower()
    if "search_text" in airport_lookup.columns:
        contains = airport_lookup[
            airport_lookup["search_text"].astype(str).str.contains(query_text, na=False, regex=False)
        ]
        if len(contains):
            return contains.iloc[0], "airport/city text"
    return None


def resolve_airport_input(airport_lookup: pd.DataFrame, user_input: str) -> dict:
    raw_input = normalize_airport_code(user_input)
    if not raw_input:
        raise ValueError("Airport input is empty. Use ICAO/IATA such as HECA, OJAI, OMDB, or DXB.")

    found = find_airport_by_code(airport_lookup, raw_input)
    if found is None:
        raise ValueError(f"Could not match '{raw_input}'. Use an ICAO/IATA code or city/airport name.")

    row, matched_type = found
    return {
        "input": raw_input,
        "matched_type": matched_type,
        "matched_label": str(row.get("location_label", raw_input)),
        "lat": float(row["ap_lat"]),
        "lon": float(row["ap_lon"]),
    }


def nearest_graph_waypoint(lat, lon, graph, graph_nodes, graph_tree) -> dict:
    point_rad = np.radians([[float(lat), float(lon)]])
    dist_rad, index = graph_tree.query(point_rad, k=1)
    node_id = int(graph_nodes[int(index[0][0])])
    waypoint_lat, waypoint_lon = graph.nodes[node_id]["pos"]
    return {
        "waypoint_id": node_id,
        "wp_lat": float(waypoint_lat),
        "wp_lon": float(waypoint_lon),
        "snap_distance_km": float(dist_rad[0][0] * EARTH_RADIUS_KM),
    }


def snap_airport_to_graph(airport_info: dict, graph, graph_nodes, graph_tree) -> dict:
    snap = nearest_graph_waypoint(airport_info["lat"], airport_info["lon"], graph, graph_nodes, graph_tree)
    return {**airport_info, "waypoint_id": int(snap["waypoint_id"]), "snap_distance_km": float(snap["snap_distance_km"])}


def path_metrics(graph, path, use_ml=False) -> dict:
    if not path or len(path) < 2:
        return {"segments": 0, "distance_km": 0, "time_hours": 0, "fuel_proxy": 0, "avg_wind_speed_kmh": 0}

    edges = [graph[u][v] for u, v in zip(path[:-1], path[1:])]
    distance_sum = sum(edge["distance_km"] for edge in edges)
    time_sum = sum(edge["ml_pred_time_hours" if use_ml else "time_hours"] for edge in edges)
    fuel_sum = sum(edge["ml_pred_fuel_proxy" if use_ml else "fuel_proxy"] for edge in edges)

    winds = []
    for edge in edges:
        wind_speed = edge.get("wind_speed_kmh", 0)
        if wind_speed == 0:
            wind_speed = np.sqrt(edge.get("headwind_kmh", 0) ** 2 + edge.get("crosswind_kmh", 0) ** 2)
        winds.append(wind_speed)

    return {
        "segments": len(edges),
        "waypoints": len(path),
        "distance_km": distance_sum,
        "time_hours": time_sum,
        "fuel_proxy": fuel_sum,
        "avg_wind_speed_kmh": float(np.mean(winds)),
        "avg_headwind_kmh": float(np.mean([edge["headwind_kmh"] for edge in edges])),
        "avg_crosswind_kmh": float(np.mean([abs(edge["crosswind_kmh"]) for edge in edges])),
    }


def calculate_aircraft_fuel(time_hours, aircraft_name: str) -> float:
    if aircraft_name not in AIRCRAFT_PROFILES:
        aircraft_name = list(AIRCRAFT_PROFILES.keys())[0]
    profile = AIRCRAFT_PROFILES[aircraft_name]
    time_hours = max(float(time_hours), 0.0)
    trip_fuel = time_hours * profile["cruise_fuel_flow_lbs_per_hr"]
    total_lbs = (
        trip_fuel * (1 + profile["contingency_fuel_pct"] / 100.0)
        + profile["reserve_fuel_lbs"]
        + profile["taxi_fuel_lbs"]
        + profile["extra_fuel_lbs"]
    )
    return total_lbs * 0.45359237


def format_hours(hours) -> str:
    hours = max(float(hours), 0.0)
    h = int(hours)
    m = int(round((hours - h) * 60))
    if m == 60:
        h += 1
        m = 0
    return f"{h}h {m:02d}m"


def route_risk_label(metrics: dict):
    score = (
        max(metrics.get("avg_headwind_kmh", 0), 0) * 0.5
        + abs(metrics.get("avg_crosswind_kmh", 0)) * 0.8
        + metrics.get("avg_wind_speed_kmh", 0) * 0.35
    )
    if score >= 45:
        return "High", score
    if score >= 25:
        return "Medium", score
    return "Low", score


def select_key_route_points(path, max_points=5):
    if not path:
        return []
    if len(path) <= max_points:
        return list(path)
    indices = np.linspace(0, len(path) - 1, max_points, dtype=int)
    return [path[index] for index in indices]


def format_key_route_coordinates_inline(path, graph, departure_airport, destination_airport, max_points=5) -> str:
    key_points = select_key_route_points(path, max_points=max_points)
    if not key_points:
        return ""
    parts = []
    for index, node_id in enumerate(key_points):
        is_first, is_last = index == 0, index == len(key_points) - 1
        if is_first:
            title = departure_airport.get("matched_label", "Departure")
            coord_text = f"Lat: {departure_airport['lat']:.4f}, Lon: {departure_airport['lon']:.4f}"
        elif is_last:
            title = destination_airport.get("matched_label", "Destination")
            coord_text = f"Lat: {destination_airport['lat']:.4f}, Lon: {destination_airport['lon']:.4f}"
        else:
            lat, lon = graph.nodes[node_id].get("pos", (None, None))
            title = graph.nodes[node_id].get("name", "Route Point") or "Route Point"
            coord_text = f"Lat: {float(lat):.4f}, Lon: {float(lon):.4f}"
        parts.append(
            f'<span style="display:inline-block; margin:4px 6px; color:#f5f5f5; font-size:14px; line-height:1.45;">'
            f'<strong style="color:#ffffff;">{escape(str(title))}</strong><br>'
            f'<span style="color:#d1d5db;">{coord_text}</span></span>'
        )
    arrow = '<span style="display:inline-block; color:#7dd3fc; font-weight:bold; margin:0 6px; font-size:18px;">→</span>'
    return f'<div style="background:#111827; color:#f5f5f5; padding:12px; border-radius:12px; margin:8px 0; font-family:inherit;"><h3 style="color:#ffffff; font-size:16px; margin-bottom:8px;">Key Route Coordinates</h3><div style="white-space:nowrap; overflow-x:auto;">{arrow.join(parts)}</div></div>'


def run_route(graph, airport_lookup: pd.DataFrame, departure_input: str, destination_input: str, aircraft_name="Boeing 737"):
    """Calculate route options and return report, flow HTML, comparison DataFrame, and map HTML."""
    try:
        graph_nodes, graph_tree = build_graph_index(graph)
        if aircraft_name not in AIRCRAFT_PROFILES:
            aircraft_name = "Boeing 737"

        departure_airport = snap_airport_to_graph(
            resolve_airport_input(airport_lookup, departure_input), graph, graph_nodes, graph_tree
        )
        destination_airport = snap_airport_to_graph(
            resolve_airport_input(airport_lookup, destination_input), graph, graph_nodes, graph_tree
        )

        source = int(departure_airport["waypoint_id"])
        target = int(destination_airport["waypoint_id"])
        if source == target:
            raise ValueError("Departure and destination snapped to the same routing waypoint.")
        if source not in graph.nodes or target not in graph.nodes:
            raise nx.NetworkXNoPath("Departure or destination waypoint is outside the connected routing graph.")

        route_specs = [
            ("Shortest Distance", "distance_km", False),
            ("Fastest Time", "time_hours", False),
            ("AI Optimized", "ml_smart_cost", True),
        ]

        route_paths = {}
        rows = []
        for label, weight, use_ml in route_specs:
            path = nx.shortest_path(graph, source=source, target=target, weight=weight)
            route_paths[label] = path
            metrics = path_metrics(graph, path, use_ml=use_ml)
            total_fuel_kg = calculate_aircraft_fuel(metrics["time_hours"], aircraft_name)
            risk_label, risk_score = route_risk_label(metrics)
            rows.append({
                "Route Option": label,
                "Segments": int(metrics["segments"]),
                "Waypoints": int(metrics.get("waypoints", len(path))),
                "Distance (km)": round(metrics["distance_km"], 2),
                "Flight Time": format_hours(metrics["time_hours"]),
                "Time (hours)": round(metrics["time_hours"], 3),
                "Fuel Proxy": round(metrics["fuel_proxy"], 2),
                "Total Fuel (kg)": round(total_fuel_kg, 2),
                "Total Fuel (lbs)": round(total_fuel_kg / 0.45359237, 2),
                "Avg Wind (km/h)": round(metrics["avg_wind_speed_kmh"], 2),
                "Avg Headwind (km/h)": round(metrics["avg_headwind_kmh"], 2),
                "Avg Crosswind (km/h)": round(metrics["avg_crosswind_kmh"], 2),
                "Risk": risk_label,
                "Risk Score": round(risk_score, 2),
            })

        comparison_df = pd.DataFrame(rows)
        best_row = comparison_df[comparison_df["Route Option"].eq("AI Optimized")].iloc[0]
        profile = AIRCRAFT_PROFILES[aircraft_name]

        report = f"""
### ✈️ AI Flight Route Report

**Departure:** {departure_airport['matched_label']}  
**Destination:** {destination_airport['matched_label']}  
**Aircraft:** {aircraft_name}  
**Recommended flight level:** {profile['best_flight_level']}

#### ✅ Recommended AI Route
- **Distance:** {best_row['Distance (km)']} km
- **Flight time:** {best_row['Flight Time']}
- **Total fuel:** {best_row['Total Fuel (kg)']} kg / {best_row['Total Fuel (lbs)']} lbs
- **Risk:** {best_row['Risk']} ({best_row['Risk Score']})
- **Departure snap distance:** {departure_airport['snap_distance_km']:.2f} km
- **Destination snap distance:** {destination_airport['snap_distance_km']:.2f} km
""".strip()

        flow_html = format_key_route_coordinates_inline(route_paths["AI Optimized"], graph, departure_airport, destination_airport)
        map_html = build_route_map(graph, route_paths, departure_airport, destination_airport)
        return report, flow_html, comparison_df, map_html

    except Exception as exc:
        error_report = f"""
### Route calculation failed

**Reason:** {escape(str(exc))}

Check that both airports exist in the airport lookup table and are inside the connected airway graph.
""".strip()
        return error_report, "", pd.DataFrame(), ""
