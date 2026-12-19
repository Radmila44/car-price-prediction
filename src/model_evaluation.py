import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from data_preprocessing import split_features_and_target


DATA_PATH = "data/cars_features.csv"
MODEL_PATH = "models/linear_regression_model.joblib"

print("Loading dataset...")
df = pd.read_csv(DATA_PATH)

print("Splitting features and target...")
X, y = split_features_and_target(df)

print("Creating the same train/test split...")
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
)

print("Loading trained model...")
model = joblib.load(MODEL_PATH)

print("Making predictions...")
y_pred = model.predict(X_test)

print("Calculating regression metrics...")
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)

metrics = pd.DataFrame({
    "metric": ["MAE", "MSE", "RMSE", "R2"],
    "value": [mae, mse, rmse, r2],
})

print("\nRegression metrics:")
print(metrics.to_string(index=False))

# Tabela za analizu pojedinačnih grešaka
prediction_analysis = X_test[["make", "model", "year", "condition", "mileage_km"]].copy()
prediction_analysis["actual_price_usd"] = y_test.values
prediction_analysis["predicted_price_usd"] = y_pred.round(2)
prediction_analysis["error_usd"] = (
    prediction_analysis["actual_price_usd"] - prediction_analysis["predicted_price_usd"]
).round(2)
prediction_analysis["absolute_error_usd"] = prediction_analysis["error_usd"].abs()

print("\nRandom 10 prediction examples:")
print(prediction_analysis.sample(10, random_state=42))

print("\nTop 10 largest prediction errors:")
print(
    prediction_analysis
    .sort_values("absolute_error_usd", ascending=False)
    .head(10)
)

