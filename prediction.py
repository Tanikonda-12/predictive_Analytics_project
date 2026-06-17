import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Load Dataset
data = pd.read_csv("historical_data.csv")

print("\nDataset Preview")
print(data.head())

# Features and Target
X = data[['Month']]
y = data['Sales']

# Train Model
model = LinearRegression()
model.fit(X, y)

# Predict Historical Data
predictions = model.predict(X)

# Model Evaluation
mae = mean_absolute_error(y, predictions)
r2 = r2_score(y, predictions)

print("\nModel Performance")
print(f"MAE: {mae:.2f}")
print(f"R2 Score: {r2:.4f}")

# Forecast Next 6 Months
future_months = np.array([37, 38, 39, 40, 41, 42]).reshape(-1, 1)

future_sales = model.predict(future_months)

print("\nFuture Sales Forecast")

for month, sale in zip(range(37, 43), future_sales):
    print(f"Month {month}: ₹{sale:.2f}")

# Save Forecast Results
forecast_df = pd.DataFrame({
    'Month': range(37, 43),
    'Predicted_Sales': future_sales
})

forecast_df.to_csv('forecast_results.csv', index=False)

print("\nforecast_results.csv created successfully!")

# Plot
plt.figure(figsize=(10, 5))

plt.scatter(X, y, label="Actual Sales")

plt.plot(
    X,
    predictions,
    linewidth=2,
    label="Regression Line"
)

plt.scatter(
    future_months,
    future_sales,
    marker='o',
    label="Forecasted Sales"
)

plt.xlabel("Month")
plt.ylabel("Sales")
plt.title("Sales Forecasting Using Linear Regression")
plt.legend()
plt.grid(True)

plt.savefig("sales_forecast.png")

print("sales_forecast.png created successfully!")

plt.show()