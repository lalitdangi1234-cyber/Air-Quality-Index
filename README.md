# Air-Quality-Index

# 🌍 Air Quality Index — V2.0

### Machine Learning Based Air Quality Monitoring and Next-Day AQI Prediction

![Python](https://img.shields.io/badge/Python-3.12.10-blue)
![Flask](https://img.shields.io/badge/Flask-Backend-black)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Extra%20Trees-green)
![Scikit Learn](https://img.shields.io/badge/Scikit--Learn-1.9.1-orange)
![Version](https://img.shields.io/badge/Version-2.0-purple)
![Deployment](https://img.shields.io/badge/Platform-Render-blue)

## 🌐 Live Website

https://air-quality-index-lsaz.onrender.com/

## 📌 Project Overview

Air Quality Index is an end-to-end machine learning and web development project designed to monitor air quality, visualize pollutant concentrations, and predict next-day AQI using historical air pollution data.

Version 2.0 introduces an optimized Extra Trees regression model, chronological dataset splitting, time-series cross-validation, hyperparameter tuning, detailed model evaluation, and an interactive analytics dashboard.


## 🖥️ Application Screenshots

The following screenshots show the earlier application interface.

### Homepage

![Homepage](homepage.png)

### Location Selection

![Location Selection](location-selection.png)

### Air Quality Result

![AQI Result](aqi-result.png)

### Analytics Dashboard

![Analytics Dashboard](analytics.png)

## ✨ Key Features

- Live modeled air quality information
- State, district, and location-based search
- Interactive India map
- Pollutant concentration visualization
- Hourly AQI visualization
- Next-day modeled AQI forecast
- Machine learning based AQI prediction
- Interactive model performance dashboard
- Feature importance analysis
- City-wise model evaluation
- Seen and unseen city evaluation
- Input validation and API error handling
- Responsive web interface

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Machine Learning | Scikit-learn |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Chart.js |
| Backend | Flask |
| Frontend | HTML, CSS, JavaScript |
| Maps | Leaflet.js |
| Air Quality API | Open-Meteo |
| Geocoding | Nominatim |
| Model Serialization | Joblib |
| Production Server | Gunicorn |
| Deployment | Render |
| Version Control | Git and GitHub |

## 📊 Dataset Information

The project uses historical Indian air quality data covering multiple cities.

| Parameter | Value |
|---|---:|
| Original records | 29,531 |
| Original columns | 16 |
| Records with valid AQI | 24,850 |
| Processed records | 24,343 |
| Cities | 26 |
| Input features | 13 |
| Historical period | 2015–2020 |
| Prediction target | Next-Day AQI |

## 🧠 Machine Learning Workflow

```mermaid
flowchart TD
    A[Historical AQI Dataset] --> B[Data Analysis]
    B --> C[Data Cleaning]
    C --> D[Next-Day Target Engineering]
    D --> E[Chronological Data Splitting]
    E --> F[Training Dataset]
    E --> G[Validation Dataset]
    E --> H[Testing Dataset]
    F --> I[Preprocessing Pipeline]
    I --> J[Model Training]
    J --> K[Time-Series Cross Validation]
    K --> L[Hyperparameter Tuning]
    G --> M[Model Selection]
    L --> M
    M --> N[Extra Trees Regressor]
    N --> O[Final Test Evaluation]
    H --> O
    N --> P[Flask REST API]
    P --> Q[Interactive Web Dashboard]
```

## 🧹 Data Preprocessing

- Date conversion and validation
- Duplicate record removal
- Invalid pollutant value handling
- Missing value analysis
- City-wise chronological sorting
- Next-day AQI target generation
- Consecutive date verification
- Median imputation using a machine learning pipeline
- Chronological train-validation-test splitting
- Boundary record exclusion to prevent target leakage

## 📂 Dataset Splitting

| Dataset | Records | Period |
|---|---:|---|
| Training | 12,114 | Jan 2015 – Nov 2018 |
| Validation | 5,322 | Nov 2018 – Sep 2019 |
| Testing | 6,872 | Sep 2019 – Jun 2020 |
| Total used | 24,308 | 2015–2020 |

The split is based on chronological dates rather than random sampling.

A total of 35 boundary records were excluded to prevent next-day target overlap between datasets.

## 🤖 Machine Learning Algorithms

The following regression algorithms were evaluated:

1. Linear Regression
2. Ridge Regression
3. Decision Tree Regressor
4. Random Forest Regressor
5. Gradient Boosting Regressor
6. Extra Trees Regressor

## 📈 Validation Model Comparison

| Model | Validation MAE |
|---|---:|
| Tuned Extra Trees | 29.3160 |
| Extra Trees | 29.3471 |
| Tuned Random Forest | 29.5916 |
| Random Forest | 29.9072 |
| Gradient Boosting | 30.0845 |
| Linear Regression | 32.0892 |
| Ridge Regression | 32.0904 |
| Persistence Baseline | 34.0787 |
| Decision Tree | 35.4683 |

Lower MAE indicates better predictive performance.

The tuned Extra Trees model was selected using validation MAE.

![Model Comparison](reports/advanced_model_comparison.png)

## ⚙️ Hyperparameter Tuning

RandomizedSearchCV was used with four chronological cross-validation folds.

### Selected Model Parameters

| Parameter | Value |
|---|---:|
| Algorithm | Extra Trees Regressor |
| n_estimators | 200 |
| max_depth | 15 |
| min_samples_leaf | 5 |
| min_samples_split | 5 |
| max_features | 1.0 |
| random_state | 42 |
| n_jobs | 1 |

![Hyperparameter Tuning](reports/tuning_comparison.png)

## 🏆 Final Model Performance

The selected model was evaluated on the chronological test partition.

| Metric | Extra Trees |
|---|---:|
| R² Score | 0.8664 |
| Mean Absolute Error | 19.6730 |
| Root Mean Squared Error | 38.3243 |
| Baseline MAE Improvement | 14.85% |
| Testing Records | 6,872 |
| Testing Cities | 26 |

The R² score measures regression performance and should not be interpreted as classification accuracy.

## 📉 Baseline vs Machine Learning

The persistence baseline assumes that tomorrow's AQI will equal today's AQI.

| Metric | Persistence | Extra Trees |
|---|---:|---:|
| MAE | 23.1039 | 19.6730 |
| RMSE | 48.5682 | 38.3243 |
| R² | 0.7854 | 0.8664 |

The selected model achieved a 14.85% reduction in test MAE compared with the persistence baseline.

![Baseline Comparison](reports/final/baseline_vs_ml.png)

## 🎯 Actual vs Predicted AQI

![Actual vs Predicted](reports/final/actual_vs_predicted.png)

## 📉 Prediction Error Analysis

![Prediction Error](reports/final/prediction_error.png)

## 🔍 Feature Importance

| Feature | Importance |
|---|---:|
| AQI | 44.95% |
| PM2.5 | 20.45% |
| CO | 16.14% |
| NOx | 5.42% |
| SO2 | 3.93% |
| NO | 3.33% |
| PM10 | 2.06% |
| NO2 | 1.85% |
| O3 | 0.74% |
| Toluene | 0.40% |
| Xylene | 0.33% |
| Benzene | 0.26% |
| NH3 | 0.13% |

These are model-based feature importance values, not causal effects.

![Feature Importance](reports/final/feature_importance.png)

## 🏙️ City-Wise Performance

![City Performance](reports/final/city_wise_mae.png)

### Seen vs Unseen Cities

| Metric | Seen Cities | Unseen Cities |
|---|---:|---:|
| Cities | 18 | 8 |
| Records | 5,141 | 1,731 |
| MAE | 21.2293 | 15.0510 |
| RMSE | 42.1535 | 23.5266 |
| R² | 0.8601 | 0.8841 |

Unseen cities are cities not present in the training partition. Differences in city-level AQI distributions may influence these results.

## 📅 Monthly AQI Analysis

![Monthly Analysis](reports/final/monthly_aqi_comparison.png)

## 🔬 Overfitting Analysis

![Overfitting Analysis](reports/overfitting_analysis.png)

## 📡 REST API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Main dashboard |
| GET | `/api/config` | Model configuration |
| GET | `/api/states` | Available states |
| GET | `/api/districts` | District information |
| GET | `/api/locations` | Location information |
| GET | `/api/location/search` | Geographic search |
| GET | `/api/live-aqi` | Modeled air quality data |
| POST | `/predict` | ML-based next-day AQI prediction |

## 🧪 Sample Prediction Request

```json
{
    "PM2.5": 65,
    "PM10": 120,
    "NO": 15,
    "NO2": 30,
    "NOx": 40,
    "NH3": 20,
    "CO": 1.2,
    "SO2": 12,
    "O3": 25,
    "Benzene": 2,
    "Toluene": 5,
    "Xylene": 1,
    "AQI": 150
}
```

### Sample Prediction Result

```json
{
    "model": "Extra Trees",
    "predicted_next_day_aqi": 145.67,
    "aqi_scale": "Indian AQI (historical dataset)"
}
```

This is an illustrative test input, not a real-time city forecast.

## 📁 Project Structure

```text
Air-Quality-Index/
│
├── models/
│   ├── best_aqi_model.pkl
│   └── tuned_aqi_candidate.pkl
│
├── notebooks/
│   └── AQI_Model_Training.ipynb
│
├── reports/
│   ├── advanced_model_results.csv
│   ├── advanced_model_comparison.png
│   ├── hyperparameter_tuning_results.csv
│   ├── overfitting_analysis.png
│   ├── tuning_comparison.png
│   └── final/
│
├── static/
│   ├── css/
│   │   └── style.css
│   ├── js/
│   │   └── script.js
│   ├── data/
│   │   └── model_evaluation.json
│   └── reports/
│
├── templates/
│   └── index.html
│
├── app.py
├── check_dataset.py
├── preprocess_data.py
├── split_dataset.py
├── train_advanced_model.py
├── tune_advanced_model.py
├── evaluate_final_model.py
├── requirements.txt
├── requirements-dev.txt
├── .python-version
├── .gitignore
└── README.md
```

## 🚀 Local Installation

### Clone Repository

```bash
git clone https://github.com/lalitdangi1234-cyber/Air-Quality-Index.git
cd Air-Quality-Index
```

### Create Virtual Environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

### Run Application

```powershell
python app.py
```

Open the following URL:

http://127.0.0.1:5000

## 🔄 Model Training

To reproduce the training workflow, obtain the original dataset separately and place city_day.csv inside the local dataset directory.

Install development dependencies:

```powershell
python -m pip install -r requirements-dev.txt
```

Execute the following scripts in order:

```powershell
python check_dataset.py
python preprocess_data.py
python split_dataset.py
python train_advanced_model.py
python tune_advanced_model.py
python evaluate_final_model.py
```

## ☁️ Render Deployment

Python version:

```text
3.12.10
```

Build command:

```bash
pip install -r requirements.txt
```

Start command:

```bash
gunicorn --workers 1 --threads 2 --timeout 120 app:app
```

Health check endpoint:

```text
/api/config
```

## ⚠️ Project Limitations

- The ML model was trained using historical data from 2015–2020.
- Current real-world predictive performance has not been independently verified.
- The live dashboard uses Open-Meteo modeled US AQI estimates.
- The ML prediction system uses historical Indian AQI data.
- US AQI and Indian AQI are different scales and should not be directly interchanged.
- Prediction errors increase during extreme pollution events.
- The historical test partition was held out from the V2.0 training and tuning workflow, but the underlying dataset was used in earlier project development.
- The system is intended for educational and analytical purposes and is not a substitute for official air quality advisories.

## 🔮 Future Improvements

- Integration of recent historical air quality datasets
- Weather-based feature engineering
- Multi-day AQI forecasting
- LSTM and GRU forecasting models
- Automated model retraining
- Prediction uncertainty estimation
- Automated testing and CI/CD
- Improved extreme pollution prediction

## 👨‍💻 Developer

**Lalit Dangi**

Machine Learning | Python | Data Analysis | AI Development

GitHub: https://github.com/lalitdangi1234-cyber

## ⭐ Support

If you find this project useful, consider giving the repository a star.
