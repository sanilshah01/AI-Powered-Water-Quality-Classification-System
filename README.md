# 💧 AI-Powered Water Quality Classification System

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge\&logo=python\&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Web%20Application-000000?style=for-the-badge\&logo=flask\&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-F7931E?style=for-the-badge\&logo=scikit-learn\&logoColor=white)
![Random Forest](https://img.shields.io/badge/Model-Random%20Forest-228B22?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen?style=for-the-badge)
![Accuracy](https://img.shields.io/badge/Accuracy-91.31%25-blue?style=for-the-badge)

---

## 📌 Project Overview

The **AI-Powered Water Quality Classification System** is a Machine Learning and Flask-based web application designed to determine whether a water sample is safe or unsafe for human consumption using 20 water quality parameters.

The system combines:

* Machine Learning Classification
* WHO Safety Threshold Validation
* Water Quality Scoring
* Interactive Web Dashboard
* PDF Report Generation

to provide an intelligent and user-friendly water quality assessment platform.

Users can enter the values of 20 chemical and biological water parameters and instantly receive:

* Safe / Unsafe Prediction
* Water Quality Score (0–100)
* Quality Level Assessment
* Unsafe Parameter Detection
* Top Influential Water Quality Factors
* Downloadable PDF Analysis Report

---

## 🎯 Problem Statement

Water contamination caused by heavy metals, microorganisms, and chemical pollutants poses serious health risks.

Traditional water quality analysis often requires laboratory interpretation and expert assessment.

This project aims to automate the initial water quality evaluation process using Machine Learning techniques, enabling users to quickly determine whether a water sample is safe for consumption.

---

## 📊 Dataset Information

| Property            | Details                      |
| ------------------- | ---------------------------- |
| Total Records       | 7,999                        |
| Final Records Used  | 7,996                        |
| Input Features      | 20                           |
| Target Variable     | is_safe                      |
| Classification Type | Binary Classification        |
| Safe Class          | 1                            |
| Unsafe Class        | 0                            |

The dataset contains physical, chemical, and biological indicators used to evaluate drinking water quality.


## 🧪 Water Quality Parameters

The model evaluates water quality using the following 20 parameters:

| Parameter   | Unit  | Safety Threshold |
| ----------- | ----- | ---------------- |
| Aluminium   | mg/L  | 2.8              |
| Ammonia     | mg/L  | 32.5             |
| Arsenic     | mg/L  | 0.01             |
| Barium      | mg/L  | 2.0              |
| Cadmium     | mg/L  | 0.005            |
| Chloramine  | mg/L  | 4.0              |
| Chromium    | mg/L  | 0.1              |
| Copper      | mg/L  | 1.3              |
| Fluoride    | mg/L  | 1.5              |
| Bacteria    | Count | 0                |
| Viruses     | Count | 0                |
| Lead        | mg/L  | 0.015            |
| Nitrates    | mg/L  | 10.0             |
| Nitrites    | mg/L  | 1.0              |
| Mercury     | mg/L  | 0.002            |
| Perchlorate | mg/L  | 56.0             |
| Radium      | pCi/L | 5.0              |
| Selenium    | mg/L  | 0.5              |
| Silver      | mg/L  | 0.1              |
| Uranium     | mg/L  | 0.3              |

These parameters represent a combination of heavy metals, biological contaminants, radioactive elements, and chemical pollutants commonly used in water quality assessment.

---


## 📂 Project Structure

```text
Water-Quality-Classification/
│
├── model/
│   ├── best_rf_model.joblib
│   ├── scaler.joblib
│   └── feature_importance.csv
│
├── static/
│   ├── css/
│   │   └── style.css
│   │
│   └── js/
│       └── script.js
│
├── templates/
│   └── index.html
│
├── notebook/
│   └── Water_Quality_Classification.ipynb
│
├── app.py
├── requirements.txt
├── Final_Dataset.csv
|
├── screenshots/
│   ├── Home_Page.png
│   ├── Safe_Water.png
│   ├── Unsafe_Water.png
│   └── PDF_Report.png
|
└── README.MD

```

## 🔬 Machine Learning Workflow

The project follows a complete end-to-end Machine Learning pipeline:

```text
Raw Dataset
     │
     ▼
Data Cleaning
     │
     ▼
Exploratory Data Analysis
     │
     ▼
Feature Scaling
(StandardScaler)
     │
     ▼
Train-Test Split
(80% Train / 20% Test)
     │
     ▼
Model Training
     │
     ▼
Hyperparameter Tuning
(GridSearchCV)
     │
     ▼
Best Model Selection
(Random Forest)
     │
     ▼
Model Export
(Joblib)
     │
     ▼
Flask Deployment
     │
     ▼
Web Dashboard
```

---

## 🧹 Data Preprocessing

The following preprocessing steps were performed before model training:

### Data Cleaning

* Removed invalid entries
* Converted object columns to numeric format
* Handled missing values
* Verified dataset consistency
* Removed corrupted records

### Feature Scaling

A StandardScaler was applied to all numerical features to standardize the feature distributions before model training.

```python
StandardScaler()
```

The fitted scaler was saved as:

```text
scaler.joblib
```

and automatically loaded during Flask predictions.

---

## 📈 Exploratory Data Analysis (EDA)

Several analyses were performed to understand the dataset characteristics.

### Performed Analysis

* Dataset Overview
* Missing Value Analysis
* Descriptive Statistics
* Class Distribution Analysis
* Correlation Analysis
* Feature Histograms
* Boxplots
* Pairplots
* Safety Class Comparison
* Feature Importance Investigation

### Key Findings

#### Class Imbalance

The dataset contains significantly more unsafe samples than safe samples.

```text
Unsafe Water Samples : ~88.6%
Safe Water Samples   : ~11.4%
```

Therefore, model evaluation focused on:

* Precision
* Recall
* F1 Score

instead of relying solely on accuracy.

---

#### Outliers

Several water parameters contained extreme values.

These values were retained because they represent real contamination events rather than measurement errors.

---

#### Strong Predictors

Feature importance analysis revealed that the most influential parameters include:

* Cadmium
* Aluminium
* Perchlorate
* Uranium
* Nitrates

These parameters contribute significantly to water safety classification.

---

## 🤖 Machine Learning Models Evaluated

Multiple classification algorithms were trained and compared.

| Model                        | Category             |
| ---------------------------- | -------------------- |
| Logistic Regression          | Linear Model         |
| Decision Tree                | Tree-Based Model     |
| Random Forest                | Ensemble Model       |
| Support Vector Machine (SVM) | Kernel-Based Model   |
| K-Nearest Neighbors (KNN)    | Instance-Based Model |

The best-performing model was selected based on overall performance metrics and generalization capability.

---
## 🏆 Best Model Selection

After evaluating multiple classification algorithms, the Random Forest Classifier achieved the best balance between accuracy, precision, recall, and F1-score.

### Final Selected Model

```text
Random Forest Classifier
```

The model was further optimized using GridSearchCV hyperparameter tuning.

---

## ⚙️ Hyperparameter Tuning

GridSearchCV was used to identify the optimal Random Forest configuration.

### Best Parameters

```python
{
    'max_depth': 20,
    'min_samples_leaf': 2,
    'min_samples_split': 5,
    'n_estimators': 300
}
```

---

## 📈 Final Model Performance

### Random Forest Performance

| Metric    | Score  |
| --------- | ------ |
| Accuracy  | 91.31% |
| Precision | 87.84% |
| Recall    | 78.18% |
| F1 Score  | 82.73% |

---

### Training vs Testing Accuracy

| Dataset           | Accuracy |
| ----------------- | -------- |
| Training Accuracy | 95.81%   |
| Testing Accuracy  | 91.31%   |

The small difference between training and testing accuracy indicates strong generalization performance while maintaining high predictive power.

---

## 🔑 Feature Importance Analysis

Random Forest provides feature importance scores that help identify which parameters have the greatest influence on water safety prediction.

| Rank | Parameter | Importance |
| ---- | ----------- | ---------- |
| 1 | Aluminium   | 17.57% |
| 2 | Cadmium     | 15.15% |
| 3 | Perchlorate | 7.57%  |
| 4 | Arsenic     | 7.30%  |
| 5 | Chloramine  | 6.94%  |
| 6 | Silver      | 6.16%  |
| 7 | Nitrites    | 4.42%  |
| 8 | Viruses     | 4.36%  |
| 9 | Uranium     | 4.04%  |
| 10 | Nitrates   | 3.95%  |

### Observation

Heavy metals and radioactive contaminants contribute significantly to the prediction process.

Among all parameters, Aluminium was identified as the most influential feature for determining water safety.

---

## 💧 Water Quality Score System

In addition to Machine Learning classification, the application calculates a Water Quality Score to provide a more intuitive assessment.

### Score Range

| Score    | Quality Level |
| -------- | ------------- |
| 90 – 100 | Excellent     |
| 80 – 89  | Good          |
| 65 – 79  | Fair          |
| 40 – 64  | Poor          |
| 0 – 39   | Very Poor     |

---

## 🛡️ WHO Safety Validation Layer

The system does not rely solely on Machine Learning predictions.

A WHO-inspired safety validation layer checks whether any chemical parameter exceeds its permissible safety threshold.

### Example

```text
Mercury = 0.003 mg/L
Threshold = 0.002 mg/L
```

Result:

```text
Exceeded Safety Limit
```

The application automatically identifies and highlights such parameters in the prediction dashboard.

---

## 🧠 Prediction Workflow

When a user submits water quality measurements:

```text
User Inputs
      │
      ▼
WHO Threshold Validation
      │
      ▼
Feature Scaling
      │
      ▼
Random Forest Prediction
      │
      ▼
Water Quality Score Calculation
      │
      ▼
Result Generation
      │
      ▼
PDF Report Creation
```

This hybrid approach combines Machine Learning predictions with domain-specific safety validation rules.

---
## 🌐 Flask Web Application

The trained Random Forest model has been integrated into a Flask-based web application that enables real-time water quality analysis through an interactive dashboard.

### Dashboard Features

✅ Modern Responsive User Interface

✅ Real-Time Water Quality Prediction

✅ Safe / Unsafe Classification

✅ Water Quality Score Display

✅ Quality Level Assessment

✅ Unsafe Parameter Detection

✅ Top Influential Feature Display

✅ Human-Readable Recommendations

✅ PDF Report Generation

---

## 📄 PDF Report Generator

The application includes a built-in PDF report generation system.

Users can download a detailed water quality report after each analysis.

### Report Contents

* Prediction Result
* Water Quality Score
* Quality Level
* Input Parameters
* Exceeded Safety Limits
* Top Influential Features
* Analysis Summary

---

## 📸 Application Screenshots

### 🏠 Home Dashboard

![Home Page](screenshots/Home_Page.png)

---

### ✅ Safe Water Prediction

![Safe Water Prediction](screenshots/Safe_Water.png)

---

### ❌ Unsafe Water Prediction

![Unsafe Water Prediction](screenshots/Unsafe_Water.png)

---

### 📄 Generated PDF Report

![PDF Report](screenshots/PDF_Report.png)

---

## 🚀 Installation & Setup

### Clone Repository

```bash
git clone https://github.com/sanilshah01/AI-Powered-Water-Quality-Classification-System.git

cd Water-Quality-Classification
```

---

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

### Run Flask Application

```bash
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

in your browser.

---

## 🔮 Future Improvements

* Cloud Deployment (Render / Railway / AWS)
* Batch CSV Water Analysis
* Real-Time IoT Sensor Integration
* Explainable AI (SHAP/LIME)
* Mobile Application Version

---

## 👨‍💻 About Me

**Sanil Shah**

📧 **Email:** sanilshah4969@gmail.com  
🔗 **LinkedIn:** [Sanil Shah](https://www.linkedin.com/in/sanilshah-data/)

---
