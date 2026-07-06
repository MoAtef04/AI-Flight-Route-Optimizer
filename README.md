# ✈️ AI Flight Route Optimizer

## Machine-Learning-Assisted Flight Route Optimization with Gradio

An AI project that combines **airway graph search**, **weather-aware feature engineering**, and **supervised regression models** to compare flight-route strategies and recommend an AI-optimized route.

The project is focused on the AI layer only. There is no frontend/backend architecture; the interactive demo is built with **Gradio**.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Machine Learning Pipeline](#machine-learning-pipeline)
- [Model Artifacts](#model-artifacts)
- [Model Performance](#model-performance)
- [Project Structure](#project-structure)
- [Tech Stack](#tech-stack)
- [Installation](#installation)
- [Usage](#usage)
- [Future Work](#future-work)
- [Author](#author)
- [License](#license)
- [Disclaimer](#disclaimer)

---

## 🎯 Overview

AI Flight Route Optimizer is a machine learning prototype for aviation route optimization. It represents the airway network as a graph, engineers route-level and weather-aware features, trains regression models for route-time and fuel-proxy estimation, and compares three routing strategies:

- Shortest Distance Route
- Fastest Time Route
- AI-Optimized Route

The final output is an interactive Gradio interface showing a route report, route comparison table, and map visualization.

---

## ✨ Key Features

### Machine Learning

- Regression-based flight-time estimation
- Regression-based fuel-proxy estimation
- Model comparison using MAE, RMSE, and R²
- Best-model selection using lowest RMSE
- Saved model artifacts for inference without retraining

### Route Optimization

- Airway network represented as a NetworkX graph
- Airport-to-waypoint snapping using BallTree nearest-neighbor search
- Comparison between distance-based, time-based, and AI-cost routes
- AI route cost based on predicted time, fuel proxy, weather penalty, congestion proxy, and distance

### Gradio Demo

- Simple interactive route input
- Airport code / city-name matching
- Route comparison table
- Folium map output
- AI recommendation report

---

## 🤖 Machine Learning Pipeline

```text
Raw Aviation Data
        ↓
Waypoint & Airway Cleaning
        ↓
Route Segment Construction
        ↓
Geographical Feature Engineering
        ↓
Wind / Weather Feature Engineering
        ↓
Regression Model Training
        ↓
Model Evaluation
        ↓
Best Model Selection
        ↓
Graph-Based Route Optimization
        ↓
Gradio Route Recommendation
```

---

## 🧩 Main Features

| Feature | Description |
|---|---|
| `distance_km` | Distance between route waypoints |
| `route_bearing` | Bearing of the airway segment |
| `wind_speed_kmh` | Wind speed used in the route calculation |
| `wind_dir_deg` | Wind direction in degrees |
| `headwind_kmh` | Wind component against/with the route |
| `crosswind_kmh` | Wind component perpendicular to the route |
| `effective_speed_kmh` | Speed adjusted by wind impact |
| `congestion_proxy` | Proxy for route-node branching complexity |
| `weather_penalty` | Normalized wind/weather route penalty |

---

## 🧠 Model Artifacts

```text
models/
├── best_time_model.joblib
├── best_fuel_proxy_model.joblib
├── route_graph.joblib
├── feature_columns.json
├── model_metrics.json
├── route_config.json
└── README.md
```

These files allow the Gradio app to run inference directly without retraining the models every time.

---

## 🏆 Dynamic Model Performance & Selection

The project does not depend on a single fixed machine learning model.  
Instead, it trains and evaluates multiple regression models, then selects the most suitable model based on the current dataset, engineered features, and evaluation metrics.

Because the system uses dynamic online weather features retrieved from external APIs, the best-performing model may change depending on the available weather data, route conditions, and feature values at runtime.

### Models Tested

The system compares four machine learning regression models:

| Model | Purpose |
|---|---|
| Linear Regression | Baseline regression model |
| Random Forest Regressor | Non-linear ensemble model |
| Gradient Boosting Regressor | Boosting-based regression model |
| XGBoost Regressor | Advanced gradient boosting model |

### Evaluation Metrics

The models are evaluated using regression metrics:

| Metric | Description |
|---|---|
| MAE | Measures the average absolute prediction error |
| RMSE | Penalizes larger prediction errors and is used for model comparison |
| R² Score | Measures how well the model explains the variance in the target values |

### Dynamic Best Model Selection

The best model is selected dynamically based on evaluation results, mainly using the lowest RMSE value.

```text
Best Model = model with the lowest RMSE on the evaluated data

---

## ✈️ Aircraft Profiles

The supported aircraft manual/performance values are stored as clean reference files:

```text
data/reference/aircraft_profiles.csv
data/reference/aircraft_profiles.json
```

These files were extracted from the original local SQLite database. The database itself should not be uploaded to GitHub.

## 📂 Project Structure

```text
AI_Flight_Route_Optimizer/
│
├── app.py                         # Gradio application
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
│
├── models/                        # Trained model and route graph artifacts
│   ├── best_time_model.joblib
│   ├── best_fuel_proxy_model.joblib
│   ├── route_graph.joblib
│   ├── feature_columns.json
│   ├── model_metrics.json
│   ├── route_config.json
│   └── README.md
│
├── src/
│   └── flight_route_ai/
│       ├── config.py
│       ├── data_loading.py
│       ├── features.py
│       ├── model_loader.py
│       ├── routing.py
│       └── visualization.py
│
├── notebooks/
│   └── ai_route_optimizer.ipynb
│
├── data/
│   ├── reference/airport_lookup.csv
│   ├── sample/
│   └── raw/                       # Raw files are ignored by Git
│
├── reports/
│   └── model_results.csv
│
├── scripts/
│   └── train_models.py
│
└── tests/
```

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| Language | Python |
| ML | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Graph Search | NetworkX |
| Nearest-Neighbor Search | BallTree |
| Visualization | Folium, Matplotlib |
| Interface | Gradio |
| Model Saving | Joblib |

---

## ⚙️ Installation

```bash
git clone https://github.com/your-username/ai-flight-route-optimizer.git
cd ai-flight-route-optimizer

python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

---

## 🚀 Usage

Run the Gradio app:

```bash
python app.py
```

Example inputs:

```text
Departure: HECA
Destination: OJAI
Aircraft: Boeing 737
```

---

## 📈 Future Work

- Replace fuel proxy with real historical fuel-burn data
- Add cross-validation and hyperparameter tuning
- Add SHAP feature-importance analysis
- Add MLflow experiment tracking
- Add unit tests for routing and feature engineering
- Add Docker support
- Expand the route network beyond the current regional dataset

---

## 👤 Author

**Mohamed Atef Abdelrazik**

AI / Machine Learning Developer

---

## 📄 License

This project is released under the MIT License.

---

## ⚠️ Disclaimer

This is an AI prototype for portfolio and research purposes. It is not certified for real aviation operations and must not be used for dispatch, navigation, aircraft control, or safety-critical decisions.
