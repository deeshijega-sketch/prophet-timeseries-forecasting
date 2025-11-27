"""
forecast_prophet_optuna.py
Demonstrates Prophet forecasting with Optuna hyperparameter tuning.

Produces:
 - best hyperparameters found
 - fitted model and forecast plot saved as forecast.png

If no data.csv is present, uses example_data.csv included.
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from prophet import Prophet
import optuna
from sklearn.metrics import mean_squared_error
from math import sqrt

DATA_FILE = "data.csv"
if not os.path.exists(DATA_FILE):
    DATA_FILE = "example_data.csv"

df = pd.read_csv(DATA_FILE, parse_dates=["ds"])
df = df.sort_values("ds").reset_index(drop=True)

# simple train/test split: last 20% as test
n = len(df)
cut = int(n * 0.8)
train_df = df.iloc[:cut].copy()
test_df = df.iloc[cut:].copy()

def eval_params(trial):
    # hyperparameters to tune
    cps = trial.suggest_loguniform("changepoint_prior_scale", 0.001, 0.5)
    sps = trial.suggest_loguniform("seasonality_prior_scale", 0.01, 10)
    seasonality_mode = trial.suggest_categorical("seasonality_mode", ["additive","multiplicative"])
    m = Prophet(changepoint_prior_scale=cps,
                seasonality_prior_scale=sps,
                seasonality_mode=seasonality_mode,
                weekly_seasonality=True, yearly_seasonality=False, daily_seasonality=False)
    try:
        m.fit(train_df)
        future = m.make_future_dataframe(periods=len(test_df), freq='D')
        forecast = m.predict(future)
        pred = forecast['yhat'].iloc[-len(test_df):].values
        rmse = sqrt(mean_squared_error(test_df['y'].values, pred))
    except Exception as e:
        # if model fails, return large loss
        print("Trial failed:", e)
        return 1e6
    return rmse

def objective(trial):
    return eval_params(trial)

if __name__ == "__main__":
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=20, n_jobs=1)
    print("Best params:", study.best_params)
    # fit final model
    best = study.best_params
    m = Prophet(changepoint_prior_scale=best["changepoint_prior_scale"],
                seasonality_prior_scale=best["seasonality_prior_scale"],
                seasonality_mode=best.get("seasonality_mode","additive"),
                weekly_seasonality=True, yearly_seasonality=False, daily_seasonality=False)
    m.fit(df)
    future = m.make_future_dataframe(periods=30, freq='D')
    forecast = m.predict(future)
    # plot
    fig = m.plot(forecast)
    plt.title("Forecast (Prophet) - saved to forecast.png")
    fig.savefig("forecast.png")
    print("Forecast saved to forecast.png")
