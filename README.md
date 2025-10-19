# ARIMA (AutoRegressive Integrated Moving Average) Analysis

This project implements ARIMA time series modeling and analysis to identify the underlying model that generated a synthetic time series dataset.

## Overview

The project demonstrates a complete ARIMA modeling workflow including:
- Data generation and visualization
- Model identification through differencing and autocorrelation analysis  
- Parameter estimation and model comparison
- Cross-validation and grid search optimization
- Forecasting and model interpretation

## Key Functions

The project uses several utility functions from [`utils.py`](utils.py):

- [`tsplot`](utils.py): Creates time series plots with ACF and PACF
- [`plot_diagnostics`](utils.py): Generates diagnostic plots for residual analysis
- [`forecast_plot`](utils.py): Visualizes forecast results with confidence intervals
- [`cross_validate_arima`](utils.py): Performs time series cross-validation


## Dependencies

Install the required packages:

```bash
pip install -r requirements.txt
```

The project requires:
- matplotlib
- numpy
- pandas
- scikit-learn
- statsmodels
- tqdm

## Usage

1. Open [`main.ipynb`](main.ipynb) in Jupyter Notebook
2. Run all cells sequentially to reproduce the complete analysis
3. The notebook includes detailed explanations and visualizations for each step
