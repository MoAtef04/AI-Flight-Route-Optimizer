# Data

This project uses aviation waypoint, airway, and airport datasets.

The original raw files are intentionally not required for the Gradio demo because the repository contains prebuilt model and route-graph artifacts.

To retrain from scratch, place the raw files here:

```text
data/raw/nav_waypoints.xlsx
data/raw/airways_extract.xlsx
data/raw/openflights_airports_clean.xlsx
```

Do not upload restricted or proprietary navigation datasets publicly unless their license allows redistribution.


## Aircraft Reference Profiles

Aircraft manual/performance values for the three supported aircraft are stored in:

```text
data/reference/aircraft_profiles.csv
data/reference/aircraft_profiles.json
```

Do not upload the original SQLite database file to GitHub. It may include unnecessary tables such as users, cached weather, generated plans, or raw navigation data.
