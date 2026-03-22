import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

# -------------------
# Load dataset
# -------------------
@st.cache_data
def load_data():
    securities = pd.read_csv(r"C:\Users\HP\Downloads\stock price prediction\securities.csv")
    prices = pd.read_csv(r"C:\Users\HP\Downloads\stock price prediction\prices.csv")
    return securities, prices

securities, prices = load_data()

# -------------------
# Streamlit UI
# -------------------
st.set_page_config(page_title="Stock Price Prediction", layout="wide")

st.title("📈 Stock Price Prediction App")

# Dropdown for company
companies = securities["Security"].unique()
selected_company = st.selectbox("Select a company:", companies)

# Date input
selected_date = st.date_input("Select a date:")

# -------------------
# Filter data
# -------------------
company_ticker = securities.loc[securities["Security"] == selected_company, "Ticker symbol"].values[0]
company_data = prices[prices["symbol"] == company_ticker]

if company_data.empty:
    st.warning("No price data available for this company.")
else:
    company_data.loc[:, "date"] = pd.to_datetime(company_data["date"])
    company_data = company_data.sort_values("date")

    # Features (using only 'close' with lag for simplicity)
    company_data["prev_close"] = company_data["close"].shift(1)
    company_data = company_data.dropna()

    X = company_data[["prev_close"]]
    y = company_data["close"]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, shuffle=False, test_size=0.2)

    # Train model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Predict
    company_data["predicted"] = model.predict(X)

    # -------------------
    # Display results
    # -------------------
    st.subheader(f"📊 Predicted Stock Prices for {selected_company}")

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(company_data["date"], company_data["close"], label="Actual Price", color="blue")
    ax.plot(company_data["date"], company_data["predicted"], label="Predicted Price", color="red")
    ax.set_xlabel("Date")
    ax.set_ylabel("Stock Price")
    ax.legend()
    st.pyplot(fig)

    # Show prediction for user-selected date
    future_price = None
    if selected_date in company_data["date"].values:
        prev_close = company_data.loc[company_data["date"] == selected_date, "prev_close"].values[0]
        future_price = model.predict([[prev_close]])[0]

    if future_price:
        st.success(f"📅 Predicted stock price for {selected_company} on {selected_date}: **₹{future_price:.2f}**")
    else:
        st.warning("Selected date not available in dataset range.")
