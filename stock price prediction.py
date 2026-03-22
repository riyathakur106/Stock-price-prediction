# Stock Price Prediction (Cleaned Code)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score
from keras.models import Sequential
from keras.layers import LSTM, GRU, Dense, Dropout
from keras.optimizers import Adam
from keras.callbacks import ReduceLROnPlateau, ModelCheckpoint

# ===============================
# Load Data
# ===============================
import pandas as pd

# Load datasets from Downloads
df = pd.read_csv(r"C:\Users\HP\Downloads\stock price prediction\prices.csv")
comp_info = pd.read_csv(r"C:\Users\HP\Downloads\stock price prediction\securities.csv")

print("Prices shape:", df.shape)
print("Securities shape:", comp_info.shape)

# Choose one company (e.g., Yahoo)
ticker = "YHOO"
stocks = np.array(df[df.symbol == ticker].close).reshape(-1, 1)

# ===============================
# Preprocessing
# ===============================
scaler = MinMaxScaler(feature_range=(0, 1))
stocks_scaled = scaler.fit_transform(stocks)

# Train-test split
train_size = int(len(stocks_scaled) * 0.8)
train, test = stocks_scaled[:train_size], stocks_scaled[train_size:]

# Function to create dataset with lookback
def process_data(data, n_features=10):
    X, y = [], []
    for i in range(len(data) - n_features):
        X.append(data[i:i+n_features, 0])
        y.append(data[i+n_features, 0])
    return np.array(X), np.array(y)

n_features = 10
trainX, trainY = process_data(train, n_features)
testX, testY = process_data(test, n_features)
stocksX, stocksY = process_data(stocks_scaled, n_features)

# Reshape for RNN input
trainX = trainX.reshape(trainX.shape[0], 1, trainX.shape[1])
testX = testX.reshape(testX.shape[0], 1, testX.shape[1])
stocksX = stocksX.reshape(stocksX.shape[0], 1, stocksX.shape[1])

# ===============================
# Model Building
# ===============================
model = Sequential()
model.add(GRU(256, input_shape=(1, n_features), return_sequences=True))
model.add(Dropout(0.4))
model.add(LSTM(256))
model.add(Dropout(0.4))
model.add(Dense(64, activation="relu"))
model.add(Dense(1))

model.compile(loss="mean_squared_error", optimizer=Adam(0.0005), metrics=["mse"])
print(model.summary())

# Callbacks
checkpoint = ModelCheckpoint("stock_model.keras", monitor="val_loss", save_best_only=True, verbose=1)
lr_reduce = ReduceLROnPlateau(monitor="val_loss", factor=0.1, patience=2, verbose=1)

# Train model
history = model.fit(trainX, trainY, epochs=50, batch_size=128,
                    validation_data=(testX, testY),
                    callbacks=[checkpoint, lr_reduce])

# ===============================
# Predictions & Evaluation
# ===============================
def evaluate_and_plot(X, Y, label):
    preds = model.predict(X)
    preds = scaler.inverse_transform(preds)
    Y = scaler.inverse_transform(Y.reshape(-1, 1))
    
    print(f"{label} R2 Score:", r2_score(Y, preds))
    
    plt.figure(figsize=(12,6))
    plt.plot(Y, 'b', label="Actual")
    plt.plot(preds, 'r', label="Predicted")
    plt.title(f"{label} - Actual vs Predicted")
    plt.xlabel("Time")
    plt.ylabel("Stock Price")
    plt.legend()
    plt.grid(True)
    plt.show()
    return preds, Y

# Evaluate
test_pred, testY_real = evaluate_and_plot(testX, testY, "Test Data")
train_pred, trainY_real = evaluate_and_plot(trainX, trainY, "Train Data")
stocks_pred, stocksY_real = evaluate_and_plot(stocksX, stocksY, "Full Data")

# ===============================
# Save Results
# ===============================
results = df[df.symbol == ticker].iloc[n_features:].reset_index(drop=True)
results["Predicted_Close"] = stocks_pred
results.to_csv("results.csv", index=False)
print("Results saved to results.csv")
