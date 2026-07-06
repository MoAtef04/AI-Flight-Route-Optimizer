# Reference Data

This folder contains small reference files required by the Gradio demo.

## Files

| File | Description |
|---|---|
| `airport_lookup.csv` | Airport lookup table used to match ICAO code, airport name, city, and coordinates |
| `aircraft_profiles.csv` | Extracted aircraft performance/manual values for the supported aircraft |
| `aircraft_profiles.json` | Same aircraft profiles in JSON format for easier loading |

## Important

The original SQLite database file is not included in the repository because it may contain application tables, cached data, and user-related records. Only the clean aircraft reference profiles are included.
