import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error



df = pd.read_csv("fifty_crypto_price_data.csv")  

df['Market Cap'] = df['Market Cap'].str.replace('?', '', regex=False).str.replace(',', '', regex=False)
df['Market Cap'] = pd.to_numeric(df['Market Cap'], errors='coerce')
df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)
df = df.sort_values(by='Date')
df = df.dropna()

df['Year'] = df['Date'].dt.year
df['Month'] = df['Date'].dt.month
df['Day'] = df['Date'].dt.day
df['Price Range'] = df['High'] - df['Low']
df['Volatility %'] = ((df['High'] - df['Low']) / df['Open']) * 100

features = ['Open', 'High', 'Low', 'Volume', 'Market Cap',
            'Price Range', 'Volatility %', 'Year', 'Month', 'Day']
target = 'Close'

X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

lr = LinearRegression()
rf = RandomForestRegressor(random_state=42)

lr.fit(X_train, y_train)
rf.fit(X_train, y_train)
import joblib
joblib.dump(rf, "random_forest_model.pkl")

def evaluate_model(y_true, y_pred, model_name):
    return {
        "Model": model_name,
        "R2 Score": r2_score(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred))
    }

y_pred_lr = lr.predict(X_test)
y_pred_rf = rf.predict(X_test)


results = [
    evaluate_model(y_test, y_pred_lr, "Linear Regression"),
    evaluate_model(y_test, y_pred_rf, "Random Forest")
]

results_df = pd.DataFrame(results)
print("📋 Model Comparison:\n")
print(results_df)

plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred_rf, alpha=0.5, color='green')
plt.plot([y.min(), y.max()], [y.min(), y.max()], '--r')
plt.xlabel("Actual Close Price")
plt.ylabel("Predicted Close Price")
plt.title("Actual vs Predicted Closing Price (Random Forest)")
plt.grid(True)
plt.tight_layout()

# ✅ Save the plot instead of showing
plt.savefig("static/prediction_plot.png")
plt.close()



sample_row = X.iloc[10]
actual_close = y.iloc[10]
predicted_close = rf.predict([sample_row])[0]

print("\n🔮 Sample Prediction (from dataset row index 10):")
print(f"Actual Close Price   : ₹{actual_close:.2f}")
print(f"Predicted Close Price: ₹{predicted_close:.2f}")
