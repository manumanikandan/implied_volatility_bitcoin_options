# Implied Volatility Prediction Models

This project implements and compares different machine learning models for predicting implied volatility in options markets.

## Project Structure

```
ML Project/
├── scripts/
│   ├── xgboost_model.py       # XGBoost implementation
│   ├── random_forest_model.py # Random Forest implementation
│   ├── model_comparison.py    # Model comparison script
│   ├── processed_train.csv    # Training data (70% split)
│   └── processed_test.csv     # Test data (30% split)
├── models/                    # Saved model files
├── plots/                     # Visualization outputs
└── results/                   # Comparison metrics
```

## Models

The project currently implements two types of models:

1. **XGBoost** - A gradient boosting framework that uses tree-based learning algorithms
2. **Random Forest** - An ensemble learning method building multiple decision trees

Both models are specialized for ATM (At-The-Money) and non-ATM options, as these options tend to exhibit different behavior patterns.

## Features

The models use a variety of features including:

- Price-based features (spot price, strike price, moneyness)
- Time-to-expiry features
- Historical volatility
- Option Greeks (delta, gamma, vega, theta)
- Derived interaction features

## Data Split

The data is pre-split into training (70%) and test (30%) sets:
- `processed_train.csv` - Used for model training and hyperparameter tuning
- `processed_test.csv` - Used exclusively for final model evaluation and comparison

This consistent data split ensures fair comparison between different model implementations.

## Usage

### Training Models

To train the XGBoost model:

```bash
python scripts/xgboost_model.py
```

To train the Random Forest model:

```bash
python scripts/random_forest_model.py
```

### Comparing Models

To compare the performance of the trained models on the test set:

```bash
python scripts/model_comparison.py
```

This will generate various comparison plots and metrics in the `plots/` and `results/` directories.

### ATM LSTM benchmarking and baselines

`scripts/lstm_model.py` is specifically for At-The-Money (ATM) options. It builds ATM-focused features, performs chronological splits, and benchmarks three model families per TTM bucket (3m/6m/1y): XGBoost, LightGBM, and an LSTM sequence model. It also runs external validation on `processed_test.csv` and saves artifacts.

```bash
python scripts/lstm_model.py
```

Outputs include model files (`xgb_model_*.json`, `lgbm_model_*.txt`, `lstm_best_model.pth`), comparison tables (`model_rmse_r2_config_comparison.csv`, `model_metrics_comparison.csv`), and plots (sliding-window RMSE/R², feature importances, predicted vs actual).



## Model Comparison

The comparison evaluates models based on:

- **RMSE** (Root Mean Squared Error)
- **MAE** (Mean Absolute Error) 
- **MAPE** (Mean Absolute Percentage Error)
- **R²** (Coefficient of Determination)
- **Inference Time**

All metrics are calculated on the same test set to ensure consistent evaluation.


## Data

The models expect a CSV file with the following columns:

- `spot_close` - Underlying asset price
- `strike_price` - Option strike price
- `T` - Time to expiry (in years)
- `implied_volatility` - Target variable
- `option_type` - Call (1) or Put (0)
- `moneyness` - Ratio of spot price to strike price
- `delta`, `gamma`, `vega`, `theta` - Option Greeks
- `historical_volatility` - Past volatility of the underlying asset

## Future Work

- Implement additional models (Neural Networks, GARCH, etc.)
- Feature importance analysis across models
- Time series cross-validation
- Hyperparameter optimization
- Portfolio-based evaluation metrics
