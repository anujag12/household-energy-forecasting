# Household Energy Forecasting
This project explores how machine learning can predict household electricity consumption from historical time-series data. Accurate energy forecasting is important for smart grids, sustainable planning, and helping households understand and reduce their energy use.
Using the Individual Household Electric Power Consumption dataset, the project builds a complete forecasting pipeline: cleaning the raw data and handling missing values, resampling minute-level readings into hourly averages, and engineering time-based features such as hour, day of week, and month. After exploratory data analysis to study daily and seasonal patterns, four models are trained and compared — Linear Regression, Random Forest, Gradient Boosting, and XGBoost — and evaluated with MAE, RMSE, and R². The tree-based ensemble models clearly outperform the linear baseline, with Gradient Boosting giving the strongest overall results.
The notebook is fully documented so each step is easy to follow and reproduce. Future improvements include adding lag features and weather data, and experimenting with deep learning models such as LSTM.
Tech stack: Python, pandas, NumPy, scikit-learn, XGBoost, Matplotlib, Seaborn. 

Link for data set used - https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set
