"""
Cryptocurrency EDA + Machine Learning using yFinance
----------------------------------------------------
Author  : Angelin Varghese
Purpose : End-to-end EDA and ML project (GitHub Ready)
"""

# ================================
# 1. IMPORT LIBRARIES
# ================================
import pandas as pd
import numpy as np
import yfinance as yf
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

pd.set_option("display.max_columns", 40)
sns.set(style="whitegrid")

# ================================
# 2. DOWNLOAD MULTI-CRYPTO DATA
# ================================
cryptocurrencies = [
    'BNB-USD',
    'BTC-USD',
    'ETH-USD',
    'XRP-USD',
    'DOGE-USD',
    'ATOM-USD'
]

data = yf.download(
    cryptocurrencies,
    start='2021-12-30',
    end='2022-08-31',
    group_by='ticker'
)

print("\nMulti-crypto data downloaded")
print(data.tail())

# ================================
# 3. DOWNLOAD SINGLE CRYPTO (BTC)
# ================================
btc = yf.download(
    'BTC-USD',
    start='2021-12-30',
    end='2022-08-31'
)

# Fix MultiIndex columns (IMPORTANT)
if isinstance(btc.columns, pd.MultiIndex):
    btc.columns = btc.columns.get_level_values(0)

# Datetime handling
btc.index = pd.to_datetime(btc.index)
btc.sort_index(inplace=True)

# Safety check
# Handle missing Adj Close (common in crypto)
if 'Adj Close' not in btc.columns:
    print("Adj Close not found — using Close instead")
    btc['Adj Close'] = btc['Close']


# ================================
# 4. BASIC EDA
# ================================
print("\n--- HEAD ---")
print(btc.head())

print("\n--- TAIL ---")
print(btc.tail())

print("\n--- DESCRIBE ---")
print(btc.describe())

print("\n--- NULL VALUES ---")
print(btc.isnull().sum())

btc.dropna(inplace=True)

# ================================
# 5. EDA VISUALIZATIONS
# ================================
sns.histplot(btc['Adj Close'], bins=40, kde=True)
plt.title("Distribution of BTC Adjusted Close Price")
plt.xlabel("Adjusted Close Price")
plt.ylabel("Frequency")
plt.show()

# ================================
# 6. SUBPLOTS
# ================================
fig, axs = plt.subplots(2, 2, figsize=(14, 10))

axs[0, 0].plot(btc.index, btc['Adj Close'])
axs[0, 0].set_title("BTC Adjusted Close Price Over Time")

axs[0, 1].hist(btc['Volume'], bins=40)
axs[0, 1].set_title("Volume Distribution")

axs[1, 0].plot(btc.index, btc['High'], label='High')
axs[1, 0].plot(btc.index, btc['Low'], label='Low')
axs[1, 0].legend()
axs[1, 0].set_title("High vs Low Prices")

axs[1, 1].scatter(btc['Volume'], btc['Adj Close'])
axs[1, 1].set_title("Volume vs Adjusted Close")

plt.tight_layout()
plt.show()

# ================================
# 7. FEATURE ENGINEERING
# ================================
btc['MA10'] = btc['Adj Close'].rolling(10).mean()
btc['MA50'] = btc['Adj Close'].rolling(50).mean()
btc['Return'] = btc['Adj Close'].pct_change()
btc['Month'] = btc.index.month
btc['DayOfWeek'] = btc.index.dayofweek

btc.dropna(inplace=True)

# ================================
# 8. MACHINE LEARNING
# ================================
X = btc[['Open', 'High', 'Low', 'Volume', 'MA10', 'MA50', 'Month', 'DayOfWeek']]
y = btc['Adj Close']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# ================================
# 9. MODEL EVALUATION
# ================================
print("\n--- MODEL PERFORMANCE ---")
print("MAE :", mean_absolute_error(y_test, y_pred))
print("MSE :", mean_squared_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R2  :", r2_score(y_test, y_pred))

plt.figure(figsize=(12, 6))
plt.plot(y_test.values, label="Actual")
plt.plot(y_pred, label="Predicted")
plt.title("Actual vs Predicted BTC Adjusted Close Price")
plt.legend()
plt.show()

print("\nCrypto EDA + ML pipeline executed successfully.")
