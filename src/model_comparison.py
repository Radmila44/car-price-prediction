import time
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from data_preprocessing import (
    split_features_and_target,
    build_preprocessor,
)

DATA_PATH = "data/cars_features.csv"


print("Loading dataset...")
df = pd.read_csv(DATA_PATH)

print("Splitting features and target...")
X, y = split_features_and_target(df)

print("Splitting data into training and test sets...")
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
)

models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(
        n_estimators=50,
        random_state=42,
        n_jobs=-1,
    ),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    "Hist Gradient Boosting": HistGradientBoostingRegressor(random_state=42),
}

results = []

for model_name, regressor in models.items():
    print(f"\nTraining {model_name}...")
    start_time = time.time()

    model = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("regressor", regressor),
        ]
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    elapsed = time.time() - start_time
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = mse ** 0.5
    r2 = r2_score(y_test, y_pred)

    results.append({
        "model": model_name,
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "r2": round(r2, 4),
        "time_sec": round(elapsed, 1),
    })
    print(f"Done in {elapsed:.1f}s -> MAE: {mae:.2f} | RMSE: {rmse:.2f} | R2: {r2:.4f}")

results_df = pd.DataFrame(results).sort_values(by="mae", ascending=True)

print("\n" + "=" * 60)
print("FINAL MODEL COMPARISON (sorted by lowest MAE):")
print("=" * 60)
print(results_df.to_string(index=False))