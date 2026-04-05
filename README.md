# ⚡ Electricity Load Forecasting Using Agricultural Indicators

## 📌 Project Overview

This project focuses on forecasting electricity demand using machine learning techniques combined with agricultural indicators such as irrigation patterns and crop production.

Electricity consumption in agricultural regions is highly influenced by irrigation needs and seasonal crop cycles. This project integrates these external factors with historical load data to improve forecasting accuracy.

---

## 🎯 Objectives

* Forecast future electricity demand
* Incorporate agricultural features (irrigation, crop production)
* Compare multiple models
* Build an interactive Streamlit dashboard

---

## 📊 Dataset

The project uses two datasets:

1. **Electricity Load Data**

   * Hourly electricity demand
   * Features: datetime, load

2. **Crop Data**

   * Yearly agricultural statistics
   * Features: year, area, production

---

## ⚙️ Features Used

* Previous Load (`prev_load`)
* Hour of Day
* Month
* Irrigation Indicator (based on season)
* Crop Area
* Crop Production

---

## 🤖 Models Implemented

* Naive Model (Baseline)
* Random Forest Regressor
* XGBoost Regressor
* ARIMA (Time Series)
* SARIMA (Seasonal Time Series)

---

## 📈 Evaluation Metrics

* MAE (Mean Absolute Error)
* RMSE (Root Mean Squared Error)

---

## 🏆 Results Summary

| Model         | Performance |
| ------------- | ----------- |
| Random Forest | Best        |
| XGBoost       | Very Good   |
| Naive         | Baseline    |
| ARIMA         | Poor        |
| SARIMA        | Very Poor   |

👉 Machine learning models outperform traditional time-series models due to inclusion of external agricultural features.

---

## 💡 Key Insights

* Electricity demand is strongly influenced by irrigation seasons
* Agricultural activity increases load demand
* Machine learning models capture non-linear relationships better

---

## 🖥️ Streamlit Dashboard

The project includes an interactive dashboard with:

* Model selection (Random Forest / XGBoost)
* Forecast visualization
* Future prediction table
* Model performance comparison

---

## 🚀 How to Run the Project

### 1️⃣ Install Dependencies

```bash
pip install pandas numpy matplotlib scikit-learn xgboost streamlit
```

### 2️⃣ Run Streamlit App

```bash
streamlit run app.py
```

---

## 📂 Project Structure

```
📁 Electricity-Load-Forecasting
│── app.py                   # Streamlit dashboard
│── ts.ipynb                 # Jupyter notebook with full analysis
│── README.md                # Project documentation
│── .gitignore               # Files to ignore in Git
│── requirements.txt         # Project dependencies
│── Electricity_load_datasets/
│   └── hourlyLoadDataIndia.xlsx
│── Crop_dataset/
│   └── crop_yield.csv
└── Combined_dataset/
    ├── crop_yield.csv
    └── state_soil_data.csv
```

---

## ⚠️ Limitations

* Weather data not included
* SARIMA performance affected by complex patterns
* Long-term predictions may accumulate error

---

## 🔮 Future Work

* Add weather features (temperature, rainfall)
* Implement LSTM deep learning model
* Deploy model online

---

## 🎓 Conclusion

This project demonstrates that integrating agricultural indicators significantly improves electricity load forecasting. Machine learning models such as Random Forest and XGBoost provide superior performance compared to traditional time-series models.

---
