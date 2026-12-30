"""Leakage-safe chronological energy-consumption modeling."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "EnergyConsumption"
REQUIRED = {"Timestamp", "Temperature", "Humidity", "SquareFootage", "Occupancy", "HVACUsage", "LightingUsage", "RenewableEnergy", TARGET}

def prepare_data(frame: pd.DataFrame):
    missing = REQUIRED.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    data = frame.copy()
    data["Timestamp"] = pd.to_datetime(data["Timestamp"], errors="coerce")
    data[TARGET] = pd.to_numeric(data[TARGET], errors="coerce")
    data = data.dropna(subset=["Timestamp", TARGET]).sort_values("Timestamp")
    if data.empty:
        raise ValueError("No valid timestamp/target rows remain.")
    y = data[TARGET].reset_index(drop=True)
    data["Hour"] = data["Timestamp"].dt.hour
    data["DayOfWeekDerived"] = data["Timestamp"].dt.dayofweek
    data["Month"] = data["Timestamp"].dt.month
    X = data.drop(columns=["Timestamp", TARGET, "DayOfWeek"], errors="ignore").reset_index(drop=True)
    return X, y

def build_pipeline(model):
    numeric = lambda frame: frame.select_dtypes(include=["number"]).columns.tolist()
    categorical = lambda frame: frame.select_dtypes(exclude=["number"]).columns.tolist()
    preprocess = ColumnTransformer([
        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric),
        ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])
    return Pipeline([("preprocess", preprocess), ("model", model)])

def chronological_split(X, y, test_size=0.2):
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")
    split_at = int(len(X) * (1 - test_size))
    if split_at < 2 or len(X) - split_at < 1:
        raise ValueError("Not enough rows for a chronological train/test split.")
    return X.iloc[:split_at], X.iloc[split_at:], y.iloc[:split_at], y.iloc[split_at:]

def evaluate_models(X_train, X_test, y_train, y_test, random_state=42):
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=random_state, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(random_state=random_state),
    }
    results, fitted = [], {}
    cv = TimeSeriesSplit(n_splits=5)
    for name, estimator in models.items():
        pipeline = build_pipeline(estimator)
        scores = cross_validate(pipeline, X_train, y_train, cv=cv,
            scoring={"mae": "neg_mean_absolute_error", "r2": "r2"}, error_score="raise")
        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_test)
        results.append({
            "model": name,
            "cv_mae_mean": float(-scores["test_mae"].mean()),
            "cv_mae_std": float(scores["test_mae"].std()),
            "test_mae": float(mean_absolute_error(y_test, pred)),
            "test_rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
            "test_r2": float(r2_score(y_test, pred)),
        })
        fitted[name] = pipeline
    return pd.DataFrame(results).sort_values("cv_mae_mean").reset_index(drop=True), fitted

def train_from_csv(csv_path, output_dir="artifacts"):
    X, y = prepare_data(pd.read_csv(csv_path))
    X_train, X_test, y_train, y_test = chronological_split(X, y)
    results, fitted = evaluate_models(X_train, X_test, y_train, y_test)
    best = str(results.iloc[0]["model"])
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted[best], output / "energy_model.joblib")
    (output / "metrics.json").write_text(json.dumps({"selected_model": best, "results": results.to_dict(orient="records")}, indent=2), encoding="utf-8")
    results.to_csv(output / "model_comparison.csv", index=False)
    return results
