# 🚦 GridLock 2.0 – Traffic Demand Prediction

## 📌 Overview

This project was developed for the **GridLock 2.0 Hackathon**, where the objective was to predict traffic demand using historical road, weather, and location-based data.

The solution combines extensive feature engineering with machine learning techniques to capture temporal patterns, road characteristics, weather effects, and geospatial behavior to generate accurate traffic demand forecasts.

---

## 🎯 Problem Statement

Urban traffic demand fluctuates based on multiple factors such as:

- Road type
- Number of lanes
- Weather conditions
- Temperature
- Presence of landmarks
- Vehicle composition
- Time of day
- Geographical location

The goal is to predict the **traffic demand** for unseen road segments and timestamps.

---

## 📂 Dataset

### Training Data

Contains historical traffic information along with the target variable.

| Feature | Description |
|----------|------------|
| geohash | Location identifier |
| day | Day index |
| timestamp | Time of observation |
| RoadType | Type of road |
| NumberofLanes | Lane count |
| LargeVehicles | Heavy vehicle indicator/count |
| Landmarks | Nearby landmark information |
| Temperature | Environmental temperature |
| Weather | Weather condition |
| demand | Target variable |

### Test Data

Contains all features except the target demand value.

---

## ⚙️ Feature Engineering

Several engineered features were created to improve model performance.

### Time-Based Features

- Hour
- Minute
- Time in Minutes
- Peak Hour Indicators
- Day × Hour Interactions

### Geospatial Features

- Geohash Encoding
- Geohash Historical Mean Demand
- Location-Based Aggregation Statistics

### Statistical Features

- Mean Demand by:
  - Geohash
  - Hour
  - Day
  - Road Type
- Median Demand Aggregations
- Historical Traffic Patterns

### Interaction Features

- Day × Hour
- Road Type × Hour
- Weather × Temperature

---

## 🤖 Models Used

### 1. CatBoost Regressor

- Handles categorical variables efficiently
- Strong performance on tabular datasets

### 2. LightGBM Regressor

- Fast gradient boosting framework
- Effective on large datasets

### 3. XGBoost Regressor

- Robust boosting algorithm
- Excellent generalization capability

### 4. Extra Trees Regressor

- High variance reduction
- Improves ensemble diversity

---

## 🔄 Ensemble Strategy

Predictions from multiple models were combined using weighted averaging.

```python
final_prediction = (
    w1 * catboost_pred +
    w2 * lightgbm_pred +
    w3 * xgboost_pred +
    w4 * extratrees_pred
)
```

This approach improved robustness and reduced overfitting compared to individual models.

---

## 📈 Workflow

```text
Data Collection
       ↓
Data Cleaning
       ↓
Feature Engineering
       ↓
Encoding & Preprocessing
       ↓
Model Training
       ↓
Validation
       ↓
Model Blending
       ↓
Final Submission
```

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-Learn
- CatBoost
- LightGBM
- XGBoost

---

## 📊 Evaluation Metric

The competition used an **R²-based scoring system** to evaluate prediction quality.

Higher R² values indicate better prediction accuracy and stronger generalization performance.

---

## 🚀 Running the Project

### Clone Repository

```bash
git clone https://github.com/your-username/gridlock-traffic-demand-prediction.git
cd gridlock-traffic-demand-prediction
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Train Models

```bash
python train.py
```

### Generate Submission

```bash
python predict.py
```

---

## 📁 Project Structure

```text
├── data/
│   ├── train.csv
│   └── test.csv
│
├── notebooks/
│   └── experimentation.ipynb
│
├── models/
│   └── saved_models/
│
├── train.py
├── predict.py
├── requirements.txt
├── submission.csv
└── README.md
```

---

## 🔮 Future Improvements

- Geohash Neighbor Aggregation
- Advanced Time-Series Features
- Stacking Ensembles
- Hyperparameter Optimization
- Deep Learning-Based Traffic Forecasting

---

## 🏆 Hackathon Highlights

- Developed for **GridLock 2.0**
- Built an ensemble of multiple gradient boosting models
- Applied extensive feature engineering on spatial and temporal data
- Achieved strong predictive performance through model blending and aggregation techniques

---
