"""Project configuration constants."""

RANDOM_STATE = 42
BASE_TRUE_AIRSPEED_KMH = 800.0
EARTH_RADIUS_KM = 6371.0088

AI_ROUTE_WEIGHTS = {
    "distance": 0.10,
    "time": 0.20,
    "fuel": 0.40,
    "weather": 0.25,
    "congestion": 0.05,
}

AIRCRAFT_PROFILES = {
    "Boeing 737": {
        "cruise_fuel_flow_lbs_per_hr": 3016.0,
        "contingency_fuel_pct": 5.0,
        "reserve_fuel_lbs": 1510.0,
        "taxi_fuel_lbs": 113.0,
        "extra_fuel_lbs": 0.0,
        "best_flight_level": "FL350 to FL390",
    },
    "Carenado C90B King Air": {
        "cruise_fuel_flow_lbs_per_hr": 732.0,
        "contingency_fuel_pct": 5.0,
        "reserve_fuel_lbs": 60.0,
        "taxi_fuel_lbs": 8.0,
        "extra_fuel_lbs": 310.0,
        "best_flight_level": "FL160 to FL240",
    },
    "Boeing 737-8K2 NGX Winglets": {
        "cruise_fuel_flow_lbs_per_hr": 4846.0,
        "contingency_fuel_pct": 5.0,
        "reserve_fuel_lbs": 3200.0,
        "taxi_fuel_lbs": 99.0,
        "extra_fuel_lbs": 2000.0,
        "best_flight_level": "FL340 to FL390",
    },
}
