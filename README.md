# ⚡ Energy Consumption Prediction

Predicting building energy consumption from environmental and usage data with classic machine learning regression models.

## 📊 Dataset

1,000 hourly records (2022-01-01 to 2022-02-11), with no missing or duplicate rows.

| Feature | Description |
|---|---|
| Timestamp | Date and hour of the record |
| Temperature, Humidity | Environmental conditions |
| SquareFootage | Building area |
| Occupancy | Number of occupants |
| HVACUsage, LightingUsage | On / Off |
| RenewableEnergy | Renewable energy contribution |
| DayOfWeek, Holiday | Calendar information |
| **EnergyConsumption** | **Target** |

## 🔍 Workflow

1. Exploratory data analysis
2. Encoding and scaling
3. Training Linear Regression, Random Forest, Gradient Boosting and XGBoost
4. Comparing models with MAE, MSE / RMSE and R²

## 🏆 Results

Hold-out test set (20%). Errors are in **standardized units**, because the target was scaled.

| Model | MAE | MSE | R² |
|---|---|---|---|
| **Linear Regression** | **0.505** | **0.398** | **0.598** |
| Random Forest | 0.537 | 0.443 | 0.552 |
| Gradient Boosting | 0.548 | 0.469 | 0.525 |
| XGBoost | 0.596 | 0.554 | 0.440 |

## ⚠️ Known Limitations

- The scaler was fitted on the full dataset before the train/test split (data leakage).
- `DayOfWeek` does not match the dates in `Timestamp`, so the data may be synthetic or faulty.
- Results come from a single split, with no baseline model or cross-validation.

## 🚀 Getting Started

```bash
git clone https://github.com/SirShadmehr/energy-consumption-prediction.git
cd energy-consumption-prediction
pip install -r requirements.txt
jupyter notebook energy.ipynb
```

The notebook expects the dataset at `data/energy.csv`.

## 👤 Author

**Shadmehr** - [@SirShadmehr](https://github.com/SirShadmehr)
