# Air-Quality-Index

<div align="center">

<img width="100%" src="https://capsule-render.vercel.app/api?type=waving&color=0:064E3B,50:059669,100:06B6D4&height=220&section=header&text=Air%20Quality%20Index&fontSize=45&fontColor=ffffff&desc=Machine%20Learning%20Powered%20AQI%20Analysis&descAlignY=65"/>

# 🌍 Air Quality Index

### Machine Learning | Environmental Analytics | Predictive Intelligence

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine_Learning-FF6F00?style=for-the-badge)
![Scikit-learn](https://img.shields.io/badge/Scikit_Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Render](https://img.shields.io/badge/Render-46E3B7?style=for-the-badge&logo=render&logoColor=black)

[![Live Demo](https://img.shields.io/badge/Launch_Application-00C853?style=for-the-badge&logo=googlechrome&logoColor=white)](https://air-quality-index-lsaz.onrender.com/)

</div>

---

## 📌 Project Overview

Air Quality Index is a Machine Learning-based web application designed to analyze air pollution and estimate air quality for Indian locations.

The application combines a trained regression model, location-based information and a Flask backend to provide an accessible interface for air quality analysis.

## 🎯 Project Objectives

- Analyze environmental and air pollution data.
- Estimate Air Quality Index using Machine Learning.
- Provide location-based air quality information.
- Present understandable AQI categories.
- Develop and deploy an end-to-end ML application.

---

## ✨ Key Features

- Machine Learning-based AQI estimation.
- State, district and location selection.
- Flask-based backend.
- Interactive web interface.
- AQI categories and general health advisories.
- Pre-trained model integration.
- Cloud deployment using Render.

---

---

## 📸 Application Screenshots

### Home Page

![Home Page](homepage.png)

### Location Selection

![Location Selection](location-selection.png)

### AQI Result

![AQI Result](aqi-result.png)

### Analytics Dashboard

![Analytics Dashboard](analytics.png)

---


## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Backend | Flask |
| Frontend | HTML, CSS, JavaScript |
| Model Serialization | Joblib |
| Development | Jupyter Notebook, VS Code |
| Deployment | Render |
| Version Control | Git, GitHub |

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[User Interface] --> B[Flask Backend]
    B --> C[Location and Environmental Data]
    C --> D[Feature Preparation]
    D --> E[Trained ML Model]
    E --> F[AQI Estimation]
    F --> G[AQI Category and Advisory]
    G --> H[Display Results]
```

---

## 📂 Project Structure

```text
Air-Quality-Index/
│
├── models/
│   └── best_aqi_model.pkl
│
├── notebooks/
│
├── static/
│
├── templates/
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

| File / Folder | Description |
|---|---|
| models | Saved Machine Learning model |
| notebooks | Model development notebooks |
| static | Frontend static assets |
| templates | HTML templates |
| app.py | Flask backend application |
| requirements.txt | Python dependencies |
| README.md | Project documentation |

---

## 📊 Machine Learning Workflow

1. Data collection
2. Data cleaning
3. Exploratory Data Analysis
4. Feature engineering
5. Model training
6. Model evaluation
7. Model serialization
8. Backend integration
9. Application deployment

---

## 🌡️ Air Quality Index Categories

| AQI Range | Category |
|---|---|
| 0 - 50 | 🟢 Good |
| 51 - 100 | 🟢 Satisfactory |
| 101 - 200 | 🟡 Moderate |
| 201 - 300 | 🟠 Poor |
| 301 - 400 | 🔴 Very Poor |
| 401 - 500 | 🟣 Severe |

The categories help users understand the estimated level of air pollution.

---


## 📊 Dataset Information

| Parameter | Details |
|---|---|
| Dataset | city_day.csv |
| Original Records | 29,531 |
| Original Columns | 16 |
| Cleaned Records | 24,850 |
| Training-ready Records | 24,343 |
| Input Features | 13 |
| Training Samples | 19,474 |
| Testing Samples | 4,869 |
| Train-Test Split | 80:20 (Date-sorted) |
| Target Variable | Next_Day_AQI |
| Problem Type | Supervised Learning - Regression |

---

## 🧹 Data Preprocessing

- Missing target values removed.
- Date conversion and chronological sorting.
- Duplicate city-date records removed.
- Missing input values handled using median imputation.
- StandardScaler applied to Linear Regression.
- Next-day AQI target generated using consecutive dates.

---

## 🧠 Machine Learning Algorithms

The following regression algorithms were trained and evaluated:

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor

---

## 📈 Model Evaluation

| Machine Learning Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Linear Regression | 21.8024 | 38.0282 | 0.821691 |
| Decision Tree | 19.7699 | 41.4664 | 0.787990 |
| **Random Forest** | **17.9822** | **35.0346** | **0.848659** |

### 🏆 Best Performing Model

![Random Forest](https://img.shields.io/badge/Best_Model-Random_Forest-228B22?style=for-the-badge)

![R2 Score](https://img.shields.io/badge/R²_Score-0.848659-0078D4?style=for-the-badge)

![MAE](https://img.shields.io/badge/MAE-17.98-059669?style=for-the-badge)

![RMSE](https://img.shields.io/badge/RMSE-35.03-FF9800?style=for-the-badge)

Random Forest was selected as the best-performing model
based on its lowest Mean Absolute Error among the
evaluated algorithms.

### Random Forest Hyperparameters

| Parameter | Value |
|---|---|
| n_estimators | 100 |
| max_depth | 15 |
| min_samples_leaf | 3 |
| random_state | 42 |
| n_jobs | -1 |

---

## 📉 Baseline vs Machine Learning

| Approach | MAE |
|---|---:|
| Persistence Baseline | 20.88 |
| Random Forest | 17.98 |

The Random Forest model achieved approximately
13.9% lower MAE compared to the persistence baseline.

---

## 🔮 Next-Day AQI Prediction

The model uses current-day AQI and air pollutant
measurements to estimate the next day's AQI.

### Input Features

- AQI
- PM2.5
- PM10
- NO
- NO2
- NOx
- NH3
- CO
- SO2
- O3
- Benzene
- Toluene
- Xylene

### Output

Predicted Next-Day Air Quality Index.

---

## 💾 Model Serialization

The trained model is saved using Joblib.

Model file: `models/best_aqi_model.pkl`

The saved artifact contains the trained pipeline,
feature names and selected model name.

---

## ⚠️ Evaluation Limitations

The reported metrics are based on the saved notebook
evaluation results.

Further validation using strictly separated dates,
time-series cross-validation and an independent
final test set is recommended.

R² Score represents explained variance and should
not be interpreted as classification accuracy.

---


## 📊 Model Performance and Data Visualization

### 1. Machine Learning Model Comparison

![Model Comparison](notebooks/AQI_Model_Comparison.png)

### 2. Actual vs Predicted AQI

![Actual vs Predicted](notebooks/Actual_vs_Predicted.png)

### 3. Baseline vs Machine Learning

![Baseline vs ML](notebooks/Baseline_vs_ML.png)

### 4. Feature Importance

![Feature Importance](notebooks/Feature_Importance.png)

### 5. Prediction Error Analysis

![Prediction Error](notebooks/Prediction_Error.png)

### 6. Date-Wise AQI Analysis

![Date Wise AQI](notebooks/Date_Wise_AQI.png)

---

## 📓 Model Training Notebook

[View Complete ML Training Notebook](notebooks/AQI_Model_Training.ipynb)

---

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/lalitdangi1234-cyber/Air-Quality-Index.git
cd Air-Quality-Index
```

### 2. Create a virtual environment

```powershell
python -m venv venv
```

### 3. Activate the environment on Windows

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
python -m flask --app app run
```

### 6. Open the application

```text
http://127.0.0.1:5000
```

---

## 🌐 Live Deployment

The application is deployed using Render.

**Live Application:**

https://air-quality-index-lsaz.onrender.com/

The application may take some time to start after a period of inactivity.

---

## ⚠️ Limitations

- Predictions depend on model quality and available input data.
- Estimated AQI values may differ from official monitoring station readings.
- Location coverage may vary.
- External data services may experience temporary interruptions.
- This project is intended for educational and informational purposes.

---

## 🚀 Future Improvements

- Improve model evaluation and validation.
- Expand location coverage.
- Add detailed historical AQI visualizations.
- Improve API documentation.
- Add automated backend tests.
- Improve application performance.
- Add model monitoring.

---

## 👨‍💻 Developer

### Lalit Dangi

Aspiring AI/ML Engineer | Python Developer | Data Science Enthusiast

[![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github)](https://github.com/lalitdangi1234-cyber)

[![Portfolio](https://img.shields.io/badge/Portfolio-0078D4?style=for-the-badge&logo=vercel)](https://lalit-portfolio-eight.vercel.app/)

---

<div align="center">

### ⭐ If you find this project useful, consider giving it a star!

**Built with Python, Machine Learning and a passion for technology.**

<img width="100%" src="https://capsule-render.vercel.app/api?type=waving&color=0:064E3B,50:059669,100:06B6D4&height=120&section=footer"/>

</div>
