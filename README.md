# Energy Consumption Prediction

A leakage-safe regression workflow for building energy consumption.

## Methodology
- Sort records by Timestamp and reserve the final 20% as a chronological test set.
- Fit imputation, scaling, and categorical encoding inside sklearn Pipelines, using training data only.
- Derive weekday from Timestamp instead of trusting the potentially inconsistent DayOfWeek column.
- Select models with expanding-window TimeSeriesSplit cross-validation on training data only.
- Evaluate the selected model on the untouched hold-out period. MAE/RMSE are in the original target units.

## Dataset
Place the CSV at data/energy.csv. Required columns: Timestamp, Temperature, Humidity, SquareFootage, Occupancy, HVACUsage, LightingUsage, RenewableEnergy, and EnergyConsumption. Holiday is optional. Any provided DayOfWeek column is ignored and recomputed from Timestamp.

The original dataset is not included in this repository, so no real-data performance claims are made.

## Setup and run
```bash
python -m venv .venv
pip install -e ".[dev]"
pytest -q
energy-train --data data/energy.csv --output artifacts
```

Artifacts include energy_model.joblib, metrics.json, and model_comparison.csv.

## Notes
This workflow assumes time-ordered observations. For multiple buildings or irregular sampling, define grouping and evaluation accordingly before interpreting results.
