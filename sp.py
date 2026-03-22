import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, GRU, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ReduceLROnPlateau, ModelCheckpoint



# -------------------
# Load Data
# -------------------
@st.cache_data
def load_data():
    df = pd.read_csv("C:/Users/HP/Downloads/stock price prediction/prices.csv")
    comp_info = pd.read_csv("C:/Users/HP/Downloads/stock price prediction/securities.csv")
    return df, comp_info

df, comp_info = load_data()

# -------------------
# Streamlit UI
# -------------------
st.set_page_config(page_title="Stock Prediction", layout="wide")
st.title("📈 Stock Price Prediction (DL + ML)")

companies = comp_info["Security"].unique()
selected_company = st.selectbox("Select Company:", companies)
selected_date = st.date_input("Select Date")

# -------------------
# Get Company Data
# -------------------
ticker = comp_info.loc[
    comp_info["Security"] == selected_company, "Ticker symbol"
].values[0]

company_data = df[df.symbol == ticker].copy()

if company_data.empty:
    st.warning("No data available")
    st.stop()

company_data.loc[:, "date"] = pd.to_datetime(company_data["date"])
company_data = company_data.sort_values("date")

# -------------------
# ========== DL MODEL ==========
# -------------------
stocks = company_data["close"].values.reshape(-1, 1)

scaler = MinMaxScaler()
stocks_scaled = scaler.fit_transform(stocks)

def process_data(data, n_features=10):
    X, y = [], []
    for i in range(len(data) - n_features):
        X.append(data[i:i+n_features, 0])
        y.append(data[i+n_features, 0])
    return np.array(X), np.array(y)

n_features = 10
X, y = process_data(stocks_scaled, n_features)
X = X.reshape(X.shape[0], 1, X.shape[1])

MODEL_PATH = "stock_model.keras"

# Train only if model not exists
if not os.path.exists(MODEL_PATH):
    st.warning("⚠️ Training DL model (first time)...")

    model = Sequential()
    model.add(GRU(256, input_shape=(1, n_features), return_sequences=True))
    model.add(Dropout(0.4))
    model.add(LSTM(256))
    model.add(Dropout(0.4))
    model.add(Dense(64, activation="relu"))
    model.add(Dense(1))

    model.compile(loss="mse", optimizer=Adam(0.0005))

    checkpoint = ModelCheckpoint(MODEL_PATH, save_best_only=True)
    lr_reduce = ReduceLROnPlateau(patience=2)

    model.fit(X, y, epochs=5, batch_size=128, verbose=0,
              callbacks=[checkpoint, lr_reduce])

else:
    model = load_model(MODEL_PATH)

# Predictions
dl_preds = model.predict(X)
dl_preds = scaler.inverse_transform(dl_preds)
actual = scaler.inverse_transform(y.reshape(-1, 1))

# -------------------
# ========== ML MODEL ==========
# -------------------
company_data["prev_close"] = company_data["close"].shift(1)
company_data = company_data.dropna()

X_rf = company_data[["prev_close"]]
y_rf = company_data["close"]

rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_rf, y_rf)

company_data["rf_pred"] = rf_model.predict(X_rf)

# -------------------
# PLOTS
# -------------------
st.subheader("📊 Deep Learning Model (LSTM + GRU)")

fig1, ax1 = plt.subplots(figsize=(10, 4))
ax1.plot(actual, label="Actual")
ax1.plot(dl_preds, label="Predicted")
ax1.legend()
st.pyplot(fig1)

st.subheader("📊 Random Forest Model")

fig2, ax2 = plt.subplots(figsize=(10, 4))
ax2.plot(company_data["date"], company_data["close"], label="Actual")
ax2.plot(company_data["date"], company_data["rf_pred"], label="Predicted")
ax2.legend()
st.pyplot(fig2)

# -------------------
# Next Day Prediction (DL)
# -------------------
st.subheader("🔮 Next Day Prediction (DL)")

last_data = stocks_scaled[-n_features:]
last_data = last_data.reshape(1, 1, n_features)

next_price = model.predict(last_data)
next_price = scaler.inverse_transform(next_price)

st.success(f"Next Day Price: ₹{next_price[0][0]:.2f}")

# -------------------
# Selected Date Prediction (RF)
# -------------------
if selected_date in company_data["date"].values:
    prev_close = company_data.loc[
        company_data["date"] == pd.to_datetime(selected_date), "prev_close"
    ].values[0]

    rf_price = rf_model.predict([[prev_close]])[0]

    st.success(f"📅 RF Prediction on {selected_date}: ₹{rf_price:.2f}")
else:
    st.warning("Selected date not available")
