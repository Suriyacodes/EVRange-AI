import os
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    VotingRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# 1. Load dataset
df = pd.read_csv("dataset/ev_range.csv")

TARGET = "real_world_range_km"

NUMERIC = [
    "battery_capacity_kWh",
    "motor_power_kW",
    "vehicle_weight_kg",
    "drag_coefficient_Cd",
    "frontal_area_m2",
    "rolling_resistance_Cr",
    "motor_efficiency_pct",
    "ARAI_certified_range_km",
    "avg_driving_speed_kmh",
    "ambient_temperature_C",
    "passengers",
    "battery_age_years",
    "tyre_pressure_deviation_psi"
]

CATEGORICAL = [
    "ac_usage",
    "terrain_type",
    "traffic_condition",
    "driving_style",
    "city_road_type"
]

FEATURES = NUMERIC + CATEGORICAL

# Remove invalid target values
df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
df = df.dropna(subset=[TARGET]).copy()

X = df[FEATURES]
y = df[TARGET]

# 2. Hold out complete vehicle variants
groups = (
    df["make"].astype(str) + "_" +
    df["model"].astype(str) + "_" +
    df["variant"].astype(str)
)

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=groups)
)

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Unique vehicle variants:", groups.nunique())

# 3. Preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, NUMERIC),
    ("categorical", categorical_pipeline, CATEGORICAL)
])

# 4. Define models
algorithms = {
    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=120,
        random_state=42,
        n_jobs=-1
    ),

    "Extra Trees": ExtraTreesRegressor(
        n_estimators=120,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=120,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )
}

results = []
trained_models = {}

# 5. Train individual models
for name, algorithm in algorithms.items():

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", algorithm)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    results.append({
        "Model": name,
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": mean_squared_error(y_test, predictions) ** 0.5,
        "R2": r2_score(y_test, predictions)
    })

    trained_models[name] = pipeline

    print(name, "completed")

# 6. Voting Ensemble
ensemble = VotingRegressor([
    ("rf", RandomForestRegressor(
        n_estimators=120, random_state=42, n_jobs=-1
    )),
    ("et", ExtraTreesRegressor(
        n_estimators=120, random_state=42, n_jobs=-1
    )),
    ("gb", GradientBoostingRegressor(
        n_estimators=120, learning_rate=0.05,
        max_depth=3, random_state=42
    ))
])

ensemble_pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("model", ensemble)
])

ensemble_pipeline.fit(X_train, y_train)

ensemble_predictions = ensemble_pipeline.predict(X_test)

results.append({
    "Model": "Voting Ensemble",
    "MAE": mean_absolute_error(y_test, ensemble_predictions),
    "RMSE": mean_squared_error(y_test, ensemble_predictions) ** 0.5,
    "R2": r2_score(y_test, ensemble_predictions)
})

# 7. Compare models
results_df = pd.DataFrame(results)
results_df = results_df.sort_values("RMSE")

print("\n========== MODEL COMPARISON ==========")
print(results_df.round(4).to_string(index=False))

best_name = results_df.iloc[0]["Model"]

best_model = (
    ensemble_pipeline
    if best_name == "Voting Ensemble"
    else trained_models[best_name]
)

# 8. Save model and results
joblib.dump(best_model, "models/ev_range_model.pkl")

results_df.to_csv("outputs/model_comparison.csv", index=False)

metrics = {
    "best_model": best_name,
    "features": FEATURES,
    "MAE": float(results_df.iloc[0]["MAE"]),
    "RMSE": float(results_df.iloc[0]["RMSE"]),
    "R2": float(results_df.iloc[0]["R2"]),
    "training_records": len(X_train),
    "testing_records": len(X_test),
    "split_method": "GroupShuffleSplit by vehicle variant"
}

with open("outputs/metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

# 9. Visualizations
plt.figure(figsize=(9, 5))
plt.bar(results_df["Model"], results_df["RMSE"])
plt.ylabel("RMSE (km)")
plt.title("Regression Model Comparison")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("outputs/model_comparison.png", dpi=150)
plt.close()

best_predictions = best_model.predict(X_test)

plt.figure(figsize=(8, 6))
plt.scatter(y_test, best_predictions, alpha=0.5)
plt.xlabel("Actual Range (km)")
plt.ylabel("Predicted Range (km)")
plt.title("Actual vs Predicted EV Range")
plt.tight_layout()
plt.savefig("outputs/actual_vs_predicted.png", dpi=150)
plt.close()

print("\n========== TRAINING COMPLETE ==========")
print("Best model:", best_name)
print("Saved: models/ev_range_model.pkl")
print("Saved: outputs/")
