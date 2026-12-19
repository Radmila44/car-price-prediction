import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from data_preprocessing import (
    split_features_and_target,
    build_preprocessor,
)


DATA_PATH = "data/cars_features.csv"
MODEL_PATH = "models/car_price_model.joblib"


print("Loading dataset...")
df = pd.read_csv(DATA_PATH)

print("Splitting features and target...")
X, y = split_features_and_target(df)
print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")

print("Splitting data into training and test sets...")
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
)

print("Creating model pipeline...")
model = Pipeline(
    steps=[
        ("preprocessor", build_preprocessor()),
        ("regressor", RandomForestRegressor(
        n_estimators=50,
        random_state=42,
        n_jobs=-1,
    )),
    ]
)

print("Training model...")
model.fit(X_train, y_train)

print("Saving model...")
joblib.dump(model, MODEL_PATH, compress=3)
 
print(f"Model saved to: {MODEL_PATH}")

# Brza provjera prvih 10 predikcija na uzorku iz test skupa
loaded_model = joblib.load(MODEL_PATH)
sample_X = X_test.sample(10, random_state=42)
sample_y = y_test.loc[sample_X.index]
sample_predictions = loaded_model.predict(sample_X)

prediction_preview = pd.DataFrame({
    "actual_price_usd": sample_y.values,
    "predicted_price_usd": sample_predictions.round(2),
})

print("\nFirst 10 predictions preview:")
print(prediction_preview)