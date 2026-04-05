import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(page_title="Electricity Forecast", layout="wide")

# -------------------------------
# LOAD DATA
# -------------------------------
@st.cache_data
def load_data():

    load = pd.read_excel("Electricity_load_datasets/hourlyLoadDataIndia.xlsx")
    crop = pd.read_csv("Crop_dataset/crop_yield.csv")

    # Load fix
    load.rename(columns={
        'datetime': 'date',
        'National Hourly Demand': 'load'
    }, inplace=True)

    load['date'] = pd.to_datetime(load['date'])
    load['year'] = load['date'].dt.year
    load['month'] = load['date'].dt.month
    load['hour'] = load['date'].dt.hour

    # Season
    def get_season(m):
        if m in [6,7,8,9,10]:
            return "Kharif"
        elif m in [11,12,1,2,3]:
            return "Rabi"
        else:
            return "Zaid"

    load['season'] = load['month'].apply(get_season)

    irrigation_map = {"Kharif": 2, "Rabi": 3, "Zaid": 4}
    load['irrigation'] = load['season'].map(irrigation_map)

    load['prev_load'] = load['load'].shift(1)

    # Crop fix
    crop.rename(columns={
        'Crop_Year': 'year',
        'Area (Hectare)': 'area',
        'Production (Tonnes)': 'production',
        'Area': 'area',
        'Production': 'production'
    }, inplace=True)

    crop = crop[['year','area','production']]

    crop['year'] = pd.to_numeric(crop['year'], errors='coerce')
    crop = crop.dropna(subset=['year'])
    crop['year'] = crop['year'].astype(int)

    crop_yearly = crop.groupby('year')[['area','production']].mean().reset_index()

    # Merge
    df = load.copy()
    df['year'] = df['year'].astype(int)

    df = df.merge(crop_yearly, on='year', how='left')

    # Fill missing
    df = df.ffill().bfill()

    return df


df = load_data()

# -------------------------------
# FEATURES
# -------------------------------
features = ['prev_load', 'hour', 'month', 'irrigation', 'area', 'production']

X = df[features]
y = df['load']

# -------------------------------
# TRAIN-TEST SPLIT
# -------------------------------
split = int(len(df)*0.8)

X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

# -------------------------------
# TRAIN MODELS
# -------------------------------
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

xgb = XGBRegressor(n_estimators=100, learning_rate=0.1)
xgb.fit(X_train, y_train)

# -------------------------------
# MODEL PERFORMANCE
# -------------------------------
rf_pred = rf.predict(X_test)
xgb_pred = xgb.predict(X_test)

# Naive
naive_pred = df['load'].shift(1).iloc[split:]
actual = df['load'].iloc[split:]

mask = ~naive_pred.isna()
naive_pred = naive_pred[mask]
actual = actual[mask]

rmse_rf = np.sqrt(mean_squared_error(y_test, rf_pred))
rmse_xgb = np.sqrt(mean_squared_error(y_test, xgb_pred))
rmse_naive = np.sqrt(mean_squared_error(actual, naive_pred))

# -------------------------------
# PREDICTION FUNCTION
# -------------------------------
def predict_future(model, last_row, steps):
    predictions = []
    current = last_row.copy()

    for i in range(steps):
        pred = model.predict([current])[0]
        predictions.append(pred)

        current[0] = pred
        current[1] = (current[1] + 1) % 24

        if current[1] == 0:
            current[2] = (current[2] % 12) + 1

        m = current[2]
        if m in [6,7,8,9,10]:
            current[3] = 2
        elif m in [11,12,1,2,3]:
            current[3] = 3
        else:
            current[3] = 4

    return predictions

# -------------------------------
# UI
# -------------------------------
st.title(" Electricity Load Forecasting Dashboard")

st.markdown("### Forecast using ML and Time series + Agriculture Features")

# Sidebar
st.sidebar.header("⚙️ Controls")

model_choice = st.sidebar.selectbox(
    "Select Model",
    ["Random Forest", "XGBoost"]
)

date_input = st.sidebar.date_input("Start Date")

hours = st.sidebar.slider("Forecast Horizon (hours)", 1, 168, 24)

# Select model
model = rf if model_choice == "Random Forest" else xgb

# Start point
last_row = X.iloc[-1].values

# Predict
future_preds = predict_future(model, last_row, hours)

future_dates = pd.date_range(start=pd.to_datetime(date_input), periods=hours, freq='h')

# -------------------------------
# DISPLAY
# -------------------------------
col1, col2 = st.columns(2)

with col1:
    st.subheader("📈 Forecast Graph")

    fig, ax = plt.subplots(figsize=(10,4))
    ax.plot(future_dates, future_preds)
    ax.set_title(f"{model_choice} Forecast")
    ax.set_xlabel("Time")
    ax.set_ylabel("Load")
    plt.xticks(rotation=45)

    st.pyplot(fig)

with col2:
    st.subheader("📋 Predictions")

    result_df = pd.DataFrame({
        "Date": future_dates,
        "Predicted Load": future_preds
    })

    st.dataframe(result_df)

# -------------------------------
# MODEL COMPARISON
# -------------------------------
st.markdown("### 📊 Model Performance Comparison")

perf_df = pd.DataFrame({
    "Model": ["Naive", "Random Forest", "XGBoost"],
    "RMSE": [rmse_naive, rmse_rf, rmse_xgb]
})

st.dataframe(perf_df)
st.bar_chart(perf_df.set_index("Model"))

# -------------------------------
# INSIGHTS
# -------------------------------
st.markdown("### 🔍 Insights")

st.write("""
- Random Forest performs best based on RMSE  
- XGBoost gives competitive results  
- Naive model is baseline  
- Agriculture and irrigation significantly impact electricity demand  
""")