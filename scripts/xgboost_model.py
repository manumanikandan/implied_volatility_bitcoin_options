import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split, TimeSeriesSplit, RandomizedSearchCV
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import os
import shap
from scipy.stats import randint, uniform
import logging

# Configuration
PLOTS_DIR = r"D:\ML\ML Project\plots"
MODELS_DIR = r"D:\ML\ML Project\models"
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

logger = logging.getLogger(__name__)

def calculate_returns_and_volatility(df, window=24*7):  # Default 1 week of hourly data
    """
    Calculate proper returns and historical volatility for hourly data
    """
    print("\nVolatility Calculation Parameters:")
    print(f"Data frequency: Hourly")
    print(f"Lookback window: {window} hours ({window/24:.1f} days)")
    
    # Sort by timestamp if available
    if 'timestamp' in df.columns:
        df = df.sort_values('timestamp')
    
    # 1. Calculate hourly log returns with proper handling
    df['log_return'] = np.log(df['spot_close'] / df['spot_close'].shift(1))
    
    # Print return statistics before handling zeros
    print("\nInitial Return Statistics:")
    print(f"Total returns: {len(df)}")
    print(f"Zero returns: {(df['log_return'] == 0).sum()}")
    print(f"Mean return: {df['log_return'].mean():.8f}")
    print(f"Std return: {df['log_return'].std():.8f}")
    
    # 2. Handle zero returns by using minimum observed non-zero return
    zero_returns = df['log_return'] == 0
    if zero_returns.any():
        print(f"\nFound {zero_returns.sum()} zero returns out of {len(df)} total returns")
        print(f"Percentage of zero returns: {zero_returns.sum()/len(df)*100:.2f}%")
        
        # Get minimum absolute non-zero return
        min_nonzero_return = np.abs(df.loc[df['log_return'] != 0, 'log_return']).min()
        if pd.notnull(min_nonzero_return):
            print(f"Minimum non-zero return magnitude: {min_nonzero_return:.8f}")
            
            # Replace zeros with random small returns
            random_signs = np.random.choice([-1, 1], size=zero_returns.sum())
            df.loc[zero_returns, 'log_return'] = min_nonzero_return * random_signs * np.random.uniform(0.1, 0.5, size=zero_returns.sum())
    
    # Print updated return statistics
    print("\nUpdated Return Statistics:")
    print(f"Zero returns after handling: {(df['log_return'] == 0).sum()}")
    print(f"New mean return: {df['log_return'].mean():.8f}")
    print(f"New std return: {df['log_return'].std():.8f}")
    
    # 3. Calculate rolling volatility with proper annualization for hourly data
    HOURS_IN_YEAR = 252 * 24  # Trading days * hours per day
    
    # Calculate multiple volatility measures
    windows = [24, 24*3, 24*7]  # 1 day, 3 days, 1 week
    for w in windows:
        col_name = f'historical_volatility_{w}h'
        df[col_name] = (
            df['log_return']
            .rolling(window=w, min_periods=max(2, w//4))
            .std()
            * np.sqrt(HOURS_IN_YEAR)  # Annualize for hourly data
        )
    
    # Use 1-week volatility as the main measure
    target_col = f'historical_volatility_{window}h'
    df['historical_volatility'] = df[target_col]
    
    # 4. Handle missing values at the start
    vol_cols = [col for col in df.columns if col.startswith('historical_volatility')]
    for col in vol_cols:
        df[col] = df[col].fillna(method='bfill')
    
    # 5. Print volatility statistics
    print("\nVolatility Statistics (annualized):")
    for col in vol_cols:
        hours = int(col.split('_')[-1][:-1]) if col != 'historical_volatility' else window
        print(f"\n{hours//24}-day volatility:")
        print(df[col].describe())
    
    # 6. Create volatility regimes using the main volatility measure
    df['vol_regime_raw'] = pd.qcut(
        df['historical_volatility'].clip(lower=df['historical_volatility'].quantile(0.01)),
        q=3,
        labels=['low', 'medium', 'high']
    )
    
    # Print regime statistics
    print("\nVolatility Regime Distribution:")
    print(df['vol_regime_raw'].value_counts(normalize=True))
    
    return df

def create_features(df):
    """
    Create engineered features for the model
    """
    print("Engineering features...")
    
    # Create a copy to avoid modifying original data
    df = df.copy()
    
    # Print data quality information for historical_volatility
    print("\nHistorical Volatility Statistics:")
    print(f"Total rows: {len(df)}")
    print(f"Zero values: {(df['historical_volatility'] == 0).sum()}")
    print(f"Null values: {df['historical_volatility'].isnull().sum()}")
    print("\nDescriptive statistics:")
    print(df['historical_volatility'].describe())
    
    # Drop non-essential string columns
    columns_to_drop = ['timestamp', 'instrument_id', 'expiry_date', 'source_x', 'source_y']
    df = df.drop([col for col in columns_to_drop if col in df.columns], axis=1)
    
    # Convert categorical columns to numeric
    if 'option_type' in df.columns:
        df['option_type'] = df['option_type'].map({'call': 1, 'put': 0})
    
    if 'is_active' in df.columns:
        df['is_active'] = df['is_active'].astype(int)
    
    try:
        # 1. Price-based features
        df['log_moneyness'] = np.log(df['moneyness'].clip(lower=1e-10))
        df['log_strike'] = np.log(df['strike_price'].clip(lower=1e-10))
        df['price_strike_ratio'] = df['option_price_usd'] / df['strike_price'].clip(lower=1e-10)
        
        # 2. Time decay features
        df['sqrt_T'] = np.sqrt(df['T'].clip(lower=0))
        df['log_T'] = np.log(df['T'].clip(lower=1e-10))
        df['T_squared'] = df['T'] ** 2
        
        # 3. Volatility features
        df['vol_price_ratio'] = df['historical_volatility'] * df['price_strike_ratio']
        df['vol_time_ratio'] = df['historical_volatility'] * df['T']
        
        # 4. Greeks interactions
        df['delta_gamma'] = df['delta'] * df['gamma']
        df['delta_vega'] = df['delta'] * df['vega']
        df['gamma_theta'] = df['gamma'] * df['theta']
        
        # 5. Moneyness interactions
        df['moneyness_T'] = df['moneyness'] * df['T']
        df['moneyness_squared'] = df['moneyness'] ** 2
        df['moneyness_vol'] = df['moneyness'] * df['historical_volatility']
        
        # 6. Market dynamics
        df['normalized_volume'] = np.log1p(df['volume'])
        
        # ATM-specific features
        df['atm_distance'] = abs(df['moneyness'] - 1.0)
        df['is_atm'] = (df['atm_distance'] < 0.05).astype(int)
        
        # Time-based features
        df['time_decay'] = np.exp(-df['T'])
        df['sqrt_time'] = np.sqrt(df['T'])
        
        # Volatility features using spot_close
        df['vol_time'] = df['historical_volatility'] * df['T']
        df['price_vol'] = df['spot_close'] * df['historical_volatility']
        
        # Create volatility regimes handling zero values
        # First, create a mask for zero volatility
        zero_vol_mask = df['historical_volatility'] == 0
        
        # Initialize vol_regime with zeros (for zero volatility)
        df['vol_regime'] = 0
        
        # For non-zero volatility values, create regimes
        non_zero_vol = df.loc[~zero_vol_mask, 'historical_volatility']
        if len(non_zero_vol) > 0:
            # Create quantiles for non-zero values
            df.loc[~zero_vol_mask, 'vol_regime'] = pd.qcut(
                non_zero_vol,
                q=2,  # Split non-zero values into 2 groups (making 3 total with zero)
                labels=[1, 2],  # 0 is already assigned to zero volatility
                duplicates='drop'
            ).astype(int)
        
        print("\nVolatility Regime Distribution:")
        print(df['vol_regime'].value_counts(normalize=True))
        
    except Exception as e:
        print(f"Error during feature creation: {str(e)}")
        raise
    
    # Print final column types
    print("\nFinal column types:")
    print(df.dtypes)
    
    print("\nFeature engineering complete.")
    print(f"Final feature set shape: {df.shape}")
    print("\nFeatures created:", df.columns.tolist())
    
    return df

def tune_hyperparameters(X_train, y_train, X_val, y_val):
    """
    Tune XGBoost hyperparameters with more conservative values
    """
    param_space = {
        'max_depth': [3, 4, 5],           # Reduced from 6
        'min_child_weight': [2, 3, 4],    # Increased from 1
        'gamma': [0.5, 1.0, 1.5],         # Increased minimum
        'subsample': [0.6, 0.7, 0.8],     # Increased minimum
        'colsample_bytree': [0.6, 0.7, 0.8],
        'learning_rate': [0.01, 0.05, 0.1],  # Reduced from 0.244
        'reg_alpha': [1.0, 1.5, 2.0],     # Increased
        'reg_lambda': [1.5, 2.0, 2.5],    # Increased
    }
    
    # Create DMatrix for XGBoost
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)
    
    # Base parameters
    base_params = {
        'objective': 'reg:squarederror',
        'eval_metric': ['rmse', 'mae'],
        'tree_method': 'hist'  # For faster training
    }
    
    best_params = None
    best_score = float('inf')
    best_iteration = 0
    
    # Random search with early stopping
    n_iterations = 50
    for i in range(n_iterations):
        params = base_params.copy()
        # Sample random parameters
        for param, values in param_space.items():
            params[param] = np.random.choice(values)
        
        # Train with early stopping
        evals_result = {}
        bst = xgb.train(
            params,
            dtrain,
            num_boost_round=1000,
            evals=[(dtrain, 'train'), (dval, 'val')],
            early_stopping_rounds=50,
            evals_result=evals_result,
            verbose_eval=False
        )
        
        # Get the best score
        best_score_current = min(evals_result['val']['rmse'])
        
        if best_score_current < best_score:
            best_score = best_score_current
            best_params = params
            best_iteration = bst.best_iteration
            
            # Log improvement
            logger.info(f"New best score: {best_score:.4f}")
            logger.info("Parameters:")
            for param, value in best_params.items():
                logger.info(f"  {param}: {value}")
    
    # Add best number of iterations to parameters
    best_params['n_estimators'] = best_iteration
    
    return best_params

def train_model(X, y, is_atm=False):
    """Train a specialized model based on option type"""
    # Set parameters based on option type
    if is_atm:
        params = {
            'objective': 'reg:squarederror',
            'max_depth': 3,
            'min_child_weight': 3,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'learning_rate': 0.01,
            'reg_alpha': 2.0,
            'reg_lambda': 2.0,
            'tree_method': 'hist'
        }
    else:
        params = {
            'objective': 'reg:squarederror',
            'max_depth': 4,
            'min_child_weight': 2,
            'subsample': 0.7,
            'colsample_bytree': 0.7,
            'learning_rate': 0.05,
            'reg_alpha': 1.5,
            'reg_lambda': 1.5,
            'tree_method': 'hist'
        }
    
    # Create time-based weights
    time_weights = np.exp(-0.5 * X['T'].values)
    
    # Prepare cross-validation
    cv = TimeSeriesSplit(n_splits=5)
    
    # Convert to DMatrix with weights
    dtrain = xgb.DMatrix(X, label=y, weight=time_weights)
    
    # Train with early stopping
    model = xgb.train(
        params,
        dtrain,
        num_boost_round=1000,
        early_stopping_rounds=50,
        evals=[(dtrain, 'train')],
        verbose_eval=100
    )
    
    return model

def evaluate_model(model, X_test, y_test, feature_names):
    """
    Enhanced model evaluation with additional metrics
    """
    print("\nEvaluating model performance...")
    
    # Make predictions
    dtest = xgb.DMatrix(X_test, label=y_test, feature_names=feature_names)
    y_pred = model.predict(dtest)
    
    # Calculate metrics
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
    
    print(f"Test RMSE: {rmse:.4f}")
    print(f"Test R²: {r2:.4f}")
    print(f"Test MAE: {mae:.4f}")
    print(f"Test MAPE: {mape:.2f}%")
    
    # Enhanced visualizations
    fig = plt.figure(figsize=(20, 15))
    
    # 1. Predicted vs Actual with density
    ax1 = plt.subplot(221)
    sns.kdeplot(
        x=y_test,
        y=y_pred,
        cmap='viridis',
        fill=True,
        ax=ax1
    )
    ax1.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    ax1.set_xlabel('Actual Implied Volatility')
    ax1.set_ylabel('Predicted Implied Volatility')
    ax1.set_title('Predicted vs Actual Values (with density)')
    
    # 2. Enhanced Residuals Plot
    residuals = y_test - y_pred
    ax2 = plt.subplot(222)
    sns.scatterplot(
        x=y_pred,
        y=residuals,
        alpha=0.5,
        ax=ax2
    )
    ax2.axhline(y=0, color='r', linestyle='--')
    ax2.set_xlabel('Predicted Values')
    ax2.set_ylabel('Residuals')
    ax2.set_title('Residuals vs Predicted Values')
    
    # 3. Feature Importance with confidence intervals
    importance_scores = model.get_score(importance_type='gain')
    importance_df = pd.DataFrame(
        {'Feature': list(importance_scores.keys()),
         'Importance': list(importance_scores.values())}
    )
    importance_df = importance_df.sort_values('Importance', ascending=True)
    
    ax3 = plt.subplot(223)
    sns.barplot(
        data=importance_df.tail(15),
        x='Importance',
        y='Feature',
        ax=ax3,
        orient='h'
    )
    ax3.set_title('Top 15 Feature Importance (Gain)')
    
    # 4. Enhanced Residuals Distribution
    ax4 = plt.subplot(224)
    sns.histplot(residuals, kde=True, ax=ax4, bins=50)
    ax4.axvline(x=0, color='r', linestyle='--')
    ax4.set_title('Distribution of Residuals')
    
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'xgboost_evaluation_enhanced.png'))
    plt.close()
    
    # Save detailed metrics
    metrics = {
        'rmse': rmse,
        'r2': r2,
        'mae': mae,
        'mape': mape,
        'residuals': residuals
    }
    
    # Save feature importance with more details
    importance_df['Importance_Percentage'] = importance_df['Importance'] / importance_df['Importance'].sum() * 100
    importance_df = importance_df.sort_values('Importance', ascending=False)
    importance_df.to_csv(os.path.join(PLOTS_DIR, 'xgboost_feature_importance_detailed.csv'), index=False)
    
    return metrics

def analyze_shap_values(model, X_test, feature_names):
    """
    Analyze SHAP values for model interpretability
    """
    print("\nCalculating SHAP values...")
    
    # Calculate SHAP values
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    
    # Create SHAP summary plot
    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values, X_test, feature_names=feature_names, show=False)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'shap_summary.png'))
    plt.close()
    
    # Create SHAP dependence plots for top features
    importance = np.abs(shap_values).mean(0)
    top_indices = importance.argsort()[-5:][::-1]
    
    for idx in top_indices:
        plt.figure(figsize=(10, 6))
        shap.dependence_plot(idx, shap_values, X_test, feature_names=feature_names, show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, f'shap_dependence_{feature_names[idx]}.png'))
        plt.close()

def main():
    try:
        # Load data
        print("Loading data...")
        data_path = os.path.join(os.path.dirname(__file__), "processed_train.csv")
        print(f"Attempting to load data from: {data_path}")
        df = pd.read_csv(data_path)
        
        # Create features
        df = create_features(df)
        
        # Split data into ATM and non-ATM
        atm_mask = (abs(df['moneyness'] - 1.0) < 0.05)
        
        # Prepare features
        feature_cols = ['spot_close', 'strike_price', 'T', 'historical_volatility', 
                       'moneyness', 'time_decay', 'sqrt_time', 'vol_time', 
                       'price_vol', 'vol_regime', 'atm_distance', 'is_atm',
                       'delta', 'gamma', 'vega', 'theta',  # Added Greeks
                       'option_type']  # Added option type
        
        # Train ATM model
        print("Training ATM model...")
        X_atm = df[atm_mask][feature_cols]
        y_atm = df[atm_mask]['implied_volatility']
        atm_model = train_model(X_atm, y_atm, is_atm=True)
        
        # Train non-ATM model
        print("Training non-ATM model...")
        X_non_atm = df[~atm_mask][feature_cols]
        y_non_atm = df[~atm_mask]['implied_volatility']
        non_atm_model = train_model(X_non_atm, y_non_atm, is_atm=False)
        
        # Save models
        print("Saving models...")
        atm_model.save_model(os.path.join(MODELS_DIR, 'xgboost_model_atm.json'))
        non_atm_model.save_model(os.path.join(MODELS_DIR, 'xgboost_model_non_atm.json'))
        
        print("\nModel training completed successfully!")
        
    except Exception as e:
        print(f"Error occurred: {str(e)}")
        raise

if __name__ == "__main__":
    main() 