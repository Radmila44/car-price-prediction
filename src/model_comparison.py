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

# 1. Ponovo uzimamo pobjednički model (Random Forest)
best_model = Pipeline(
    steps=[
        ("preprocessor", build_preprocessor()),
        ("regressor", RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)),
    ]
)
best_model.fit(X_train, y_train)

# 2. Prikaz 10 primjera stvarnih vs predviđenih cijena na test skupu
y_pred_best = best_model.predict(X_test)
preview = X_test[["make", "model", "year", "mileage_km", "fuel_type"]].copy()
preview["actual_usd"] = y_test.values
preview["predicted_usd"] = y_pred_best.round(2)
print("\nRandom Forest - 10 primjera sa test skupa:")
print(preview.sample(10, random_state=42))

# 3. Provjera konkretnog automobila iz zadatka (VW Golf 2014)
golf_2014 = pd.DataFrame([{
    "make": "volkswagen", "model": "golf", "year": 2014,
    "condition": "with mileage", "mileage_km": 180000,
    "fuel_type": "diesel", "volume_cm3": 1600, "color": "black",
    "transmission": "mechanics", "drive_unit": "front-wheel drive",
    "segment": "c", "car_age": 5, "km_per_year": 30000.0,
    "vehicle_category": "city_compact", "mileage_ratio_to_segment": 1.2,
    "make_model": "volkswagen_golf", "is_electric": 0, "is_awd": 0
}])
print(f"\nProcjena za VW Golf (2014): {best_model.predict(golf_2014)[0]:.2f} USD")

# 4. Prikaz stvarnih oglasa za VW Golf (2014) iz dataseta radi poređenja
similar_cars = df[
    (df["make"] == "volkswagen") & (df["model"] == "golf") & (df["year"] == 2014)
][["make", "model", "year", "fuel_type", "mileage_km", "volume_cm3", "priceUSD"]]

print("\nStvarni oglasi za VW Golf (2014) u datasetu:")
print(similar_cars.to_string(index=False))
