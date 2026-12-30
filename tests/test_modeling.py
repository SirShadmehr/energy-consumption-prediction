import numpy as np
import pandas as pd
import pytest
from energy_consumption.modeling import chronological_split, prepare_data

def sample_frame(n=30):
    return pd.DataFrame({
        "Timestamp": pd.date_range("2024-01-01", periods=n, freq="h"),
        "Temperature": np.linspace(10, 20, n), "Humidity": np.linspace(30, 60, n),
        "SquareFootage": 1200, "Occupancy": np.arange(n) % 5,
        "HVACUsage": np.where(np.arange(n) % 2, "On", "Off"),
        "LightingUsage": np.where(np.arange(n) % 3, "On", "Off"),
        "RenewableEnergy": np.linspace(0, 1, n), "Holiday": "No",
        "DayOfWeek": "intentionally-wrong", "EnergyConsumption": np.linspace(100, 150, n),
    })

def test_prepare_data_derives_calendar_features_and_sorts():
    X, y = prepare_data(sample_frame().iloc[::-1].reset_index(drop=True))
    assert X["DayOfWeekDerived"].iloc[0] == 0
    assert X["Hour"].iloc[0] == 0
    assert "DayOfWeek" not in X
    assert y.iloc[0] == 100

def test_chronological_split_keeps_future_rows_in_test():
    X, y = prepare_data(sample_frame())
    Xtr, Xte, ytr, yte = chronological_split(X, y)
    assert len(Xtr) == 24 and len(Xte) == 6
    assert ytr.iloc[-1] < yte.iloc[0]

def test_prepare_data_rejects_missing_columns():
    with pytest.raises(ValueError, match="Missing required columns"):
        prepare_data(pd.DataFrame({"Timestamp": []}))
