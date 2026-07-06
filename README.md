# ✈️ AI Flight Route Optimizer

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Regression-orange)
![Graph Search](https://img.shields.io/badge/Graph%20Search-NetworkX-purple)
![Gradio](https://img.shields.io/badge/Demo-Gradio-green)
![Status](https://img.shields.io/badge/Status-AI%20Prototype-blueviolet)
![License](https://img.shields.io/badge/License-MIT-yellow)

## Machine Learning-Based Flight Route Optimization System

**AI Flight Route Optimizer** is an artificial intelligence project that combines machine learning, graph search, aviation route data, aircraft profiles, and dynamic weather features to generate optimized flight routes.

The system uses multiple regression models to estimate route performance, then applies graph-based optimization to compare possible paths and select a suitable route based on distance, time, weather effect, and fuel-proxy cost.

The project is designed as an **AI-focused prototype** with a simple **Gradio interface** for testing and demonstration.

---

## 📋 Table of Contents

- [Overview](#overview)
- [AI Problem Statement](#ai-problem-statement)
- [Key Features](#key-features)
- [Machine Learning Pipeline](#machine-learning-pipeline)
- [Feature Engineering](#feature-engineering)
- [Dynamic Model Performance & Selection](#dynamic-model-performance--selection)
- [Route Optimization Logic](#route-optimization-logic)
- [Aircraft Profiles](#aircraft-profiles)
- [Project Structure](#project-structure)
- [Tech Stack](#tech-stack)
- [Installation](#installation)
- [Usage](#usage)
- [Results & Analysis](#results--analysis)
- [Future Work](#future-work)
- [Author](#author)
- [License](#license)
- [Disclaimer](#disclaimer)

---

## 🎯 Overview

Flight route planning depends on many factors such as route distance, waypoint structure, aircraft speed, weather conditions, wind direction, wind speed, and estimated fuel usage.

This project uses artificial intelligence to support route optimization by:

- Building a waypoint and airway graph
- Extracting aviation and weather-related features
- Training multiple machine learning regression models
- Dynamically selecting the best model based on evaluation results
- Estimating flight time and fuel-proxy cost
- Comparing different route strategies
- Displaying the optimized route using a Gradio demo interface

The main goal is not to build a traditional website, but to create an **AI-powered route optimization engine** that can be tested through a simple Gradio application.

---

## 🧠 AI Problem Statement

Traditional flight planning methods usually depend on fixed calculations and manual decision-making. These approaches may not fully consider the effect of real-time weather, wind components, aircraft profile, and route complexity.

This project treats flight route optimization as a combination of:

1. **Regression Problem**  
   Predict route-related values such as estimated flight time and fuel-proxy cost.

2. **Graph Search Problem**  
   Represent waypoints and airways as a graph, then search for an optimized route.

3. **Weather-Aware AI Problem**  
   Use dynamic online weather features from an API to improve route evaluation.

The AI engine evaluates route segments and uses machine learning predictions as part of the route optimization process.

---

## ✨ Key Features

### Machine Learning Features

- Trains and compares multiple regression models
- Supports four model types:
  - Linear Regression
  - Random Forest Regressor
  - Gradient Boosting Regressor
  - XGBoost Regressor
- Predicts estimated flight time
- Predicts fuel-proxy cost
- Uses MAE, RMSE, and R² Score for model evaluation
- Selects the best model dynamically instead of using one fixed model

### Route Optimization Features

- Builds a graph from airway and waypoint data
- Represents waypoints as graph nodes
- Represents airway segments as graph edges
- Calculates route distance
- Estimates route time
- Estimates fuel-proxy cost
- Compares route options
- Uses AI-based cost for route selection

### Weather-Aware Features

- Retrieves online weather data from an API
- Uses wind speed and wind direction
- Calculates headwind and tailwind effect
- Calculates crosswind effect
- Adjusts route evaluation based on weather impact
- Supports dynamic route scoring based on changing weather data

### Gradio Demo

- Simple AI demo interface
- User selects departure and destination airports
- System generates route output
- Displays route summary
- Shows route map
- Provides estimated distance, time, and fuel-proxy values

---

## 🤖 Machine Learning Pipeline

```text
Route / Airport / Waypoint Data
        ↓
Data Cleaning & Preprocessing
        ↓
Aircraft Profile Selection
        ↓
Online Weather Data Collection
        ↓
Feature Engineering
        ↓
Train Multiple Regression Models
        ↓
Evaluate Models Using MAE, RMSE, and R²
        ↓
Select Best Model Dynamically
        ↓
Predict Time and Fuel Proxy
        ↓
Use Predictions in Route Optimization
        ↓
Generate Optimized Route
        ↓
Display Output in Gradio
```

---

## 🧩 Feature Engineering

The model depends on engineered features created from route geometry, aircraft data, and weather conditions.

### Main Features

| Feature | Description |
|---|---|
| `distance_km` | Distance between waypoints or route points |
| `bearing_deg` | Direction of the route segment |
| `aircraft_speed` | Aircraft cruise speed from the selected aircraft profile |
| `wind_speed` | Wind speed retrieved from online weather data |
| `wind_direction` | Wind direction retrieved from online weather data |
| `headwind_component` | Wind component affecting aircraft speed forward or backward |
| `crosswind_component` | Wind component perpendicular to the route |
| `effective_ground_speed` | Adjusted speed after wind effect |
| `weather_penalty` | Penalty added according to weather influence |
| `route_complexity` | Proxy feature representing route or segment complexity |

---

## 🎯 Prediction Targets

The system focuses on regression targets related to route performance.

| Target | Description |
|---|---|
| `flight_time` | Estimated time required to complete the route |
| `fuel_proxy` | Estimated fuel-related cost used for AI optimization |

> Important: `fuel_proxy` is not certified real-world aircraft fuel consumption.  
> It is an estimated AI cost metric used to compare and optimize routes.

---

## 🏆 Dynamic Model Performance & Selection

The project does not depend on a single fixed machine learning model.

Instead, it trains and evaluates multiple regression models, then selects the most suitable model based on the current dataset, engineered features, and evaluation metrics.

Because the system uses dynamic online weather features retrieved from an external API, the best-performing model may change depending on available weather data, route conditions, aircraft profile, and feature values.

### Models Tested

The system compares four machine learning regression models:

| Model | Purpose |
|---|---|
| Linear Regression | Baseline regression model |
| Random Forest Regressor | Non-linear ensemble regression model |
| Gradient Boosting Regressor | Boosting-based regression model |
| XGBoost Regressor | Advanced gradient boosting model |

### Evaluation Metrics

The models are evaluated using regression metrics:

| Metric | Description |
|---|---|
| MAE | Measures the average absolute prediction error |
| RMSE | Penalizes larger prediction errors and is useful for model comparison |
| R² Score | Measures how well the model explains the target variance |

### Dynamic Best Model Selection

The best model is selected dynamically based on evaluation results.

```text
Best Model = model with the lowest RMSE on the evaluated data
```

This means the best model is **not always Random Forest** or any fixed algorithm.

Depending on route data, aircraft profile, online weather features, and engineered inputs, the selected model can be:

- Linear Regression
- Random Forest Regressor
- Gradient Boosting Regressor
- XGBoost Regressor

### Model Selection Flow

```text
Train Linear Regression
Train Random Forest
Train Gradient Boosting
Train XGBoost
        ↓
Evaluate each model using MAE, RMSE, and R²
        ↓
Compare model performance
        ↓
Select the best model dynamically
        ↓
Use the selected model in route optimization
```

This approach makes the AI engine more flexible because it adapts its model choice instead of relying on a hardcoded model.

---

## 🛣️ Route Optimization Logic

The route optimization engine represents aviation navigation data as a graph.

```text
Nodes = Airports / Waypoints
Edges = Airway Segments
Weights = Distance, Time, Fuel Proxy, Weather Penalty, or AI Cost
```

The system compares route options using graph search and ML-based scoring.

### Route Cost

The AI route cost combines multiple factors:

```text
AI Route Cost = Predicted Time + Fuel Proxy + Weather Penalty + Route Complexity
```

The route with the most suitable cost is selected as the optimized route.

### Route Strategies

| Route Type | Optimization Goal |
|---|---|
| Shortest Route | Minimize total distance |
| Fastest Route | Minimize estimated flight time |
| Fuel-Aware Route | Minimize fuel-proxy cost |
| AI-Optimized Route | Minimize combined AI route cost |

---

## ✈️ Aircraft Profiles

The project supports aircraft profile data used during route estimation and feature calculation.

Aircraft profiles may include values such as:

- Aircraft name
- Cruise speed
- Maximum altitude
- Fuel-related parameters
- Operational performance values

The aircraft profile affects the route calculation because different aircraft may have different speeds and performance assumptions.

Example supported aircraft profiles:

```text
Boeing 737
Carenado C90B King Air
Boeing 737-8K2 NGX Winglets
```

Aircraft profiles are stored as reference data inside:

```text
data/reference/
```

Recommended files:

```text
aircraft_profiles.csv
aircraft_profiles.json
```

---

## 📂 Project Structure

```text
AI_Flight_Route_Optimizer/
│
├── app.py
│
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
│
├── data/
│   ├── sample/
│   │   └── sample_route_data.csv
│   │
│   └── reference/
│       ├── aircraft_profiles.csv
│       ├── aircraft_profiles.json
│       └── README.md
│
├── models/
│   ├── best_time_model.joblib
│   ├── best_fuel_proxy_model.joblib
│   ├── route_graph.joblib
│   ├── feature_columns.json
│   ├── model_metrics.json
│   ├── route_config.json
│   └── README.md
│
├── notebooks/
│   └── ai_route_optimizer.ipynb
│
├── reports/
│   └── model_results.csv
│
├── outputs/
│   └── route_maps/
│
└── src/
    └── flight_route_ai/
        ├── __init__.py
        ├── model_loader.py
        ├── feature_engineering.py
        ├── route_optimizer.py
        ├── visualization.py
        ├── weather_utils.py
        └── config.py
```

---

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn, XGBoost |
| Data Processing | Pandas, NumPy |
| Graph Search | NetworkX |
| Visualization | Matplotlib, Folium |
| Demo Interface | Gradio |
| Weather Data | Online Weather API |
| Model Saving | Joblib |
| Notebook | Jupyter Notebook |

---

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/AI-Flight-Route-Optimizer.git
cd AI-Flight-Route-Optimizer
```

### 2. Create Virtual Environment

```bash
python -m venv venv
```

### 3. Activate Virtual Environment

For Windows:

```bash
venv\Scripts\activate
```

For macOS / Linux:

```bash
source venv/bin/activate
```

### 4. Install Requirements

```bash
pip install -r requirements.txt
```

---

## 🚀 Usage

### Run Gradio App

```bash
python app.py
```

After running the command, Gradio will open a local interface in the browser.

The user can select or enter route inputs, then the system generates an AI-assisted route result.

---

## 📊 Results & Analysis

The system demonstrates how machine learning can be integrated with graph-based route search to support AI-assisted flight route optimization.

### Main Results

- Loaded and processed aviation route data
- Created route-related engineered features
- Retrieved dynamic weather data from an online API
- Trained four regression models
- Compared models using MAE, RMSE, and R² Score
- Selected the best model dynamically based on performance
- Used model predictions inside the route optimization process
- Generated route summaries and route maps through Gradio

### Model Results Storage

Model evaluation results are stored in:

```text
reports/model_results.csv
models/model_metrics.json
```

These files allow the user to review which model performed best during the latest training/evaluation process.

---

## 📦 Model Artifacts

The `models/` folder contains trained model files and metadata needed for inference.

| File | Description |
|---|---|
| `best_time_model.joblib` | Trained model used for flight time prediction |
| `best_fuel_proxy_model.joblib` | Trained model used for fuel-proxy prediction |
| `route_graph.joblib` | Saved graph object used for route optimization |
| `feature_columns.json` | Feature names and expected input order |
| `model_metrics.json` | Saved model evaluation results |
| `route_config.json` | Route optimization configuration |

The Gradio app loads these files directly, so the user does not need to retrain models every time.

---

## 📈 Future Work

### AI Improvements

- Improve the quality of training data
- Replace fuel proxy with real historical aircraft fuel-burn data
- Add more aircraft profiles
- Add cross-validation for more reliable model evaluation
- Add hyperparameter tuning using GridSearchCV or Optuna
- Add model explainability using feature importance or SHAP
- Add uncertainty estimation for route prediction
- Improve weather penalty calculation
- Compare AI optimization against Dijkstra and A* baselines
- Add experiment tracking using MLflow

### Engineering Improvements

- Add unit tests for feature engineering
- Add unit tests for route optimization
- Improve error handling for API failures
- Add sample datasets for reproducible testing
- Add Docker support
- Add GitHub Actions for automated testing

---

## 👤 Author

**Mohamed Atef Abdelrazik**

AI / Machine Learning Developer

---

## 📄 License

This project is recommended to be released under the MIT License.

---

## ⚠️ Disclaimer

This project is an AI prototype for experimentation and portfolio demonstration.

It is not certified for real aviation operations and must not be used for actual flight dispatch, aircraft navigation, aircraft control, or safety-critical decision-making.
