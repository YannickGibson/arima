"""Utility functions for time series analysis and visualization."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA
from sklearn.model_selection import TimeSeriesSplit


def plot_diagnostics(data):
    """Create diagnostic plots for time series data."""
    # Create 4-part plot
    _, axes = plt.subplots(1, 2, figsize=(12, 4))


    # 1. Residuals histogram
    axes[0].hist(data, bins=20, edgecolor='k', density=True, alpha=0.6,
                    label='Histogram')
    # Add KDE
    kde = stats.gaussian_kde(data)
    x_range = np.linspace(data.min(), data.max(), 100)
    axes[0].plot(x_range, kde(x_range), color='red', linewidth=2,
                    label='KDE')
    # Add theoretical normal distribution
    mu, sigma = data.mean(), data.std()
    normal_dist = stats.norm.pdf(x_range, mu, sigma)
    axes[0].plot(x_range, normal_dist, color='green', linewidth=2,
                    linestyle='--', label='Normal Distribution')

    axes[0].set_title('Histogram')
    axes[0].set_xlabel('Value')
    axes[0].set_ylabel('Frequency')

    # 2. QQ plot
    sm.qqplot(data, line='s', ax=axes[1])
    axes[1].set_title('QQ Plot')

    plt.tight_layout()
    plt.show()


def tsplot(y, lags=15):
    """Create time series plots with ACF and PACF."""
    if not isinstance(y, pd.Series):
        y = pd.Series(y)
    
    # layout
    fig = plt.figure(figsize=(14, 6))
    layout = (2, 2)
    ts_ax = plt.subplot2grid(layout, (0, 0), colspan=2)
    acf_ax = plt.subplot2grid(layout, (1, 0))
    pacf_ax = plt.subplot2grid(layout, (1, 1))
    
    # ts plot
    y.plot(ax=ts_ax)
    ts_ax.set_title('Time series')
    
    # acf, pacf
    plot_acf(y, lags=lags, ax=acf_ax, alpha=0.5)
    plot_pacf(y, lags=lags, ax=pacf_ax, alpha=0.5, method='ywm')


def forecast_plot(data, model, steps, show_in_sample=True):
    """Plot forecast results with confidence intervals."""
    # Get data
    forecast_obj = model.get_forecast(steps=steps)
    forecast_data = forecast_obj.predicted_mean
    ci = forecast_obj.conf_int()

    # Plot the original series and forecasts
    plt.figure(figsize=(12, 6))
    if show_in_sample:
        in_sample_forecast = model.get_prediction()
        in_sample = in_sample_forecast.predicted_mean
        plt.plot(in_sample, label='In-Sample Forecast', color='orange',
                 alpha=0.7)

    plt.plot(data, label='Original Series', color='blue')
    plt.plot(range(len(data), len(data) + steps), forecast_data,
             label=f'{steps}-Step Forecast', color='red', marker='x',
             linestyle='-')
    plt.fill_between(range(len(data), len(data) + steps),
                     ci[:, 0], ci[:, 1], color='pink', alpha=0.3,
                     label='95% Confidence Interval')
    plt.title(f'Forecast of {steps} Steps Ahead')
    plt.xlabel('Step')
    plt.ylabel('Value')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def cross_validate_arima(data, order, n_splits=5, verbose=False):
    """Perform time series cross-validation for ARIMA model"""
    tscv = TimeSeriesSplit(n_splits=n_splits)
    rmse_scores = []
    mae_scores = []
    
    for train_index, test_index in tscv.split(data):
        train, test = data[train_index], data[test_index]
        if verbose:
            print(f'Train len: {len(train)}, Test len: {len(test)}')
        
        try:
            model = ARIMA(train, order=order)
            fitted_model = model.fit()
            
            # Forecast
            forecast = fitted_model.forecast(steps=len(test))
            
            # Calculate metrics
            rmse = np.sqrt(np.mean((test - forecast)**2))
            mae = np.mean(np.abs(test - forecast))
            
            rmse_scores.append(rmse)
            mae_scores.append(mae)
            
        except:
            continue
    
    return {
        'mean_rmse': np.mean(rmse_scores),
        'std_rmse': np.std(rmse_scores),
        'mean_mae': np.mean(mae_scores),
        'std_mae': np.std(mae_scores),
        'cv_scores': rmse_scores
    }
