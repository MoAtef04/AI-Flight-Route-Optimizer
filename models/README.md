# Models

This folder contains the trained machine learning artifacts used by the AI Flight Route Optimizer.

| File | Description |
|---|---|
| `best_time_model.joblib` | Trained regression model for flight-time estimation |
| `best_fuel_proxy_model.joblib` | Trained regression model for fuel-proxy estimation |
| `route_graph.joblib` | Prebuilt NetworkX airway graph with AI route weights |
| `feature_columns.json` | Feature names and expected inference order |
| `model_metrics.json` | Model evaluation metrics and artifact summary |
| `route_config.json` | Route optimization weights and constants |

The `fuel_proxy` model predicts an estimated route-cost proxy, not certified real-world aircraft fuel consumption.
