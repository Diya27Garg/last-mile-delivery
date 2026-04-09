# 🚚 Last Mile Delivery Intelligence Platform

> **An end-to-end ML + analytics system that predicts delivery delays, monitors agent fatigue, and quantifies ₹63L/month in cost savings for Blinkit-scale operations.**

![Python](https://img.shields.io/badge/Python-3.13-blue?style=flat-square&logo=python)
![XGBoost](https://img.shields.io/badge/XGBoost-88.7%25_Accuracy-green?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-Live_Dashboard-red?style=flat-square&logo=streamlit)
![Dataset](https://img.shields.io/badge/Dataset-43K_Orders-orange?style=flat-square)
![ROI](https://img.shields.io/badge/ROI-₹63L%2Fmonth-brightgreen?style=flat-square)

## 🌐 [Live Demo → Click Here to Open the App](https://last-mile-delivery-mcnmzda3vashanskxkdjje.streamlit.app/)

---

## 📌 Project Overview

Last mile delivery is the most expensive and failure-prone step in logistics — accounting for **70% of total delivery costs**. This platform diagnoses operational inefficiencies, predicts delays before they happen, and quantifies the business impact of ML-driven interventions.

Built as a consulting-style engagement framed around **Blinkit's Delhi NCR operations**.

---

## 🏆 Key Results

| Metric | Value |
|---|---|
| Model Accuracy | **88.7%** |
| Recall (catches real delays) | **89.9%** |
| F1 Score | **80.2%** |
| CV F1 (5-fold, stable) | **0.804 ± 0.010** |
| Delays prevented/month | **74,173 orders** |
| Monthly cost savings | **₹63 Lakh** |
| Annual cost savings | **₹7.57 Crore** |
| Delay rate reduction | **25.4% → 10.6%** |

---

## 🏗️ Architecture

```
📥 Raw Data (43K Amazon delivery orders)
         ↓
🧹 Cleaning + Feature Engineering
   + Haversine distance calculation
   + Agent Fatigue Score (novel feature)
         ↓
📊 EDA — 12 business insight charts
         ↓
🤖 XGBoost Delay Predictor
   + Class imbalance handling
   + 5-fold cross validation
         ↓
💰 ROI Simulator
   + Sensitivity analysis across scales
         ↓
🌐 Streamlit Dashboard (4 tabs)
   + Live delay risk predictor
   + Interactive ROI calculator
   + Agent fatigue leaderboard
```

---

## ✨ Key Features

### 😴 Agent Fatigue Score (Novel Feature)
Engineered a composite fatigue metric from shift-level data:
```python
fatigue_score = (
    0.35 × normalized_deliveries_today +
    0.35 × normalized_hours_on_shift   +
    0.30 × recent_delay_rate
)
```
Agents with **High fatigue** show significantly higher delay rates — a finding directly actionable by operations teams.

### 🤖 XGBoost Delay Predictor
- Features: distance, weather, traffic, agent rating, fatigue score, time slot, vehicle type, area
- Handles class imbalance via `scale_pos_weight`
- Outputs a **0–1 delay risk score** per order for proactive intervention

### 💰 ROI Quantification
Simulates monthly savings across company scales:

| Company Scale | Monthly Savings |
|---|---|
| Startup (10K/mo) | ₹1.3L |
| Mid-size (50K/mo) | ₹6.3L |
| Zomato (200K/mo) | ₹25.2L |
| Blinkit (500K/mo) | **₹63.0L** |
| Amazon (2M/mo) | ₹252.1L |

---

## 📁 Project Structure

```
last-mile-delivery/
├── data/
│   └── amazon_delivery.csv       # Raw dataset (not tracked)
├── src/
│   ├── cleaning.py               # Data cleaning + fatigue engineering
│   ├── eda.py                    # EDA + 12 insight charts
│   ├── model.py                  # XGBoost training + evaluation
│   └── roi_simulator.py          # ROI simulation + sensitivity analysis
├── dashboard/
│   └── dashboard.py              # Streamlit 4-tab dashboard
├── models/
│   ├── delay_model.pkl           # Trained XGBoost model
│   ├── encoders.pkl              # Label encoders
│   ├── features.pkl              # Feature list
│   └── metrics.json              # Model performance metrics
├── reports/
│   ├── charts/                   # All 12 generated charts
│   └── roi_summary.json          # ROI simulation output
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/Diya27Garg/last-mile-delivery.git
cd last-mile-delivery

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download dataset from Kaggle and place at data/amazon_delivery.csv
# https://www.kaggle.com/datasets/sujalsuthar/amazon-delivery-dataset

# 4. Run the pipeline
python src/cleaning.py
python src/eda.py
python src/model.py
python src/roi_simulator.py

# 5. Launch dashboard
streamlit run dashboard/dashboard.py
```

---

## 🛠️ Tech Stack

| Layer | Tools |
|---|---|
| Data Processing | Python, Pandas, NumPy |
| ML Model | XGBoost, Scikit-learn |
| Visualization | Matplotlib, Plotly |
| Dashboard | Streamlit |
| Model Persistence | Joblib |
| Version Control | Git, GitHub |

---

## 📊 Sample Insights

- **Cloudy weather** causes the highest delay rate at **38.2%**
- **62% of all orders** are handled by agents in High fatigue zone
- **Distance and fatigue score** are the top 2 predictors of delay
- Delays peak during **Evening time slot**
- **Metropolitan areas** have higher delay rates than semi-urban zones

---

## 💼 Role Framing

| Role | Talking Point |
|---|---|
| Data Analyst | "Analyzed 43K delivery records, built XGBoost model with 88.7% accuracy" |
| Business Analyst | "Identified top operational bottlenecks causing 25.4% SLA breach rate" |
| Consultant | "Diagnosed last-mile inefficiencies, quantified ₹63L/month savings opportunity" |
| PM | "Scoped and delivered 6-week end-to-end analytics project" |
| Techno-Functional | "Built ML pipeline with feature engineering, model training, and live API serving" |

---

## 📄 Dataset

**Amazon Delivery Dataset** — Kaggle  
43,739 delivery orders with agent details, weather, traffic, GPS coordinates, and delivery times.  
Source: https://www.kaggle.com/datasets/sujalsuthar/amazon-delivery-dataset

---

*Built by Diya Garg · B.Tech Student · Aspiring Business/Data Analyst*
