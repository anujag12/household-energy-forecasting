# Household Energy Forecasting

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anujag12/household-energy-forecasting/blob/main/household-energy-forecasting.ipynb)

**Question:** how well can calendar information alone (hour, weekday, month, year) predict a household's electricity use?

I turned minute-level power readings into hourly averages, built five calendar features, and compared four regression models on a chronological train/test split.

## Data

[Individual Household Electric Power Consumption](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set) (UCI): one household, one reading per minute from December 2006. The target is `Global_active_power` (kilowatts).

- Missing readings (marked `?`) are forward-filled, then the data is averaged per hour.
- Result: 34,589 hourly rows. Mean 1.09 kW, standard deviation 0.89 kW.
- Features: hour, day of week, month, quarter, year.
- Split without shuffling: the first 80% of hours train the models (27,671 hours); the last 20% test them (6,918 hours, about 9 months). The test period comes after the training period, and no test data is seen during training.

## Results (6,918 test hours)

| Model | RMSE (kW) | MAE (kW) | R² |
|---|---|---|---|
| **Gradient Boosting** | **0.649** | 0.499 | **0.212** |
| XGBoost | 0.669 | 0.493 | 0.162 |
| Random Forest | 0.677 | **0.480** | 0.141 |
| Linear Regression (baseline) | 0.713 | 0.576 | 0.049 |

Lower RMSE and MAE are better; higher R² is better.

## What I take from it

- Gradient Boosting has the lowest RMSE: 9% lower than the linear baseline (0.649 against 0.713). Random Forest has the lowest MAE, so the ranking depends on the metric.
- The tree models beat the linear model, but the gain is modest. The best R² is 0.21: calendar features explain about a fifth of the variation in hourly use.
- That is expected. Hour and weekday describe a typical day, but not the cold week, the guests, or what the household did an hour ago.

## Limits

- Calendar features only. There are no lag features (the previous hour, the same hour yesterday or last week) and no weather.
- No simple benchmark such as "same hour last week", so I cannot say how much the models add over a naive forecast.
- `year` is a feature, and the test period lies after the training period. Tree models cannot extrapolate a trend, so the year effect is not learned for the test years.
- One split, one household, default or hand-set model settings, no tuning and no repeated runs. Close results (Random Forest against XGBoost) are not tested for significance.

## Next steps

1. Add lag and rolling-mean features.
2. Add a same-hour-last-week benchmark.
3. Use time-series cross-validation instead of one split.
4. Try weather data and an LSTM.

## Run it

1. Download the dataset from Kaggle and upload `household_power_consumption.txt.zip` to `/content/` in Colab (click the badge above, then the file panel).
2. Run all cells.

## Tools

Python, pandas, NumPy, scikit-learn, XGBoost, Matplotlib, Seaborn.
