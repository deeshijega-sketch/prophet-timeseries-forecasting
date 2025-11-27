Advanced Time-Series Forecasting with Prophet + Optuna
================================================================================

What this project contains
- `forecast_prophet_optuna.py` : a runnable Python script that demonstrates:
    - loading time series (`ds`,`y`) from example_data.csv or your own data.csv
    - hyperparameter optimization with Optuna (changepoint_prior_scale, seasonality_prior_scale, seasonality_mode)
    - fitting Prophet with best params and plotting results
- `example_data.csv` : small sample daily series
- `requirements.txt` : packages to install
- `LICENSE` : MIT

How to run
1. (Optional) Create and activate a Python venv
2. Install requirements:
   ```
   pip install -r requirements.txt
   ```
3. Run:
   ```
   python forecast_prophet_optuna.py
   ```
   If you want to use your own data, place a `data.csv` file in the same folder with columns `ds` (YYYY-MM-DD) and `y`.

Notes
- This script uses Prophet (also known as `prophet`) and Optuna for Bayesian hyperparameter search.
- For larger datasets, increase `n_trials` in the script and consider running on a machine with sufficient memory/CPU.
