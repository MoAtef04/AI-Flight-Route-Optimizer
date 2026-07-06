"""Route map visualization utilities."""

from __future__ import annotations

import folium


def build_route_map(graph, route_paths: dict, departure_airport: dict, destination_airport: dict) -> str:
    """Build a Folium map for the route comparison output."""
    center = [
        (departure_airport["lat"] + destination_airport["lat"]) / 2,
        (departure_airport["lon"] + destination_airport["lon"]) / 2,
    ]
    route_map = folium.Map(location=center, zoom_start=5, tiles="OpenStreetMap")
    colors = {
        "AI Optimized": "red",
        "Fastest Time": "blue",
        "Shortest Distance": "green",
    }

    for label, path in route_paths.items():
        coordinates = [graph.nodes[node]["pos"] for node in path if node in graph.nodes]
        if len(coordinates) >= 2:
            folium.PolyLine(
                coordinates,
                tooltip=label,
                color=colors.get(label, "purple"),
                weight=5 if label == "AI Optimized" else 3,
                opacity=0.85,
            ).add_to(route_map)

    folium.Marker(
        [departure_airport["lat"], departure_airport["lon"]],
        tooltip="Departure",
        popup=departure_airport.get("matched_label", "Departure"),
        icon=folium.Icon(color="green", icon="plane", prefix="fa"),
    ).add_to(route_map)

    folium.Marker(
        [destination_airport["lat"], destination_airport["lon"]],
        tooltip="Destination",
        popup=destination_airport.get("matched_label", "Destination"),
        icon=folium.Icon(color="red", icon="flag-checkered", prefix="fa"),
    ).add_to(route_map)

    return route_map._repr_html_()
