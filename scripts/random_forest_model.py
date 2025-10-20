import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, TimeSeriesSplit, RandomizedSearchCV, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import os
import joblib
import logging

# Configuration
PLOTS_DIR = r"D:\ML\ML Project\plots"
MODELS_DIR = r"D:\ML\ML Project\models"
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

logger = logging.getLogger(__name__)

def calculate_returns_and_volatility(df, window=21):  # 21 trading days
    """
    Calculate historical volatility following industry standards
    """
    print("\nVolatility Calculation Parameters:")
    print(f"Data frequency: Hourly")
    print(f"Lookback window: {window} days")
    
    # Sort by timestamp if available
    if 'timestamp' in df.columns:
        df = df.sort_values('timestamp')
    
    # 1. Calculate log returns with proper handling
    df['log_return'] = np.log(df['spot_close'] / df['spot_close'].shift(1))
    
    # Print return statistics before handling zeros
    print("\nInitial Return Statistics:")
    print(f"Total returns: {len(df)}")
    print(f"Zero returns: {(df['log_return'] == 0).sum()}")
    print(f"Mean return: {df['log_return'].mean():.8f}")
    print(f"Std return: {df['log_return'].std():.8f}")
    
    # 2. Handle zero returns using Parkinson's High-Low Range
    zero_returns = df['log_return'] == 0
    if zero_returns.any():
        print(f"\nFound {zero_returns.sum()} zero returns out of {len(df)} total returns")
        print(f"Percentage of zero returns: {zero_returns.sum()/len(df)*100:.2f}%")
        
        # Use Parkinson's High-Low Range for zero returns
        if 'high' in df.columns and 'low' in df.columns:
            df.loc[zero_returns, 'log_return'] = np.log(df.loc[zero_returns, 'high'] / df.loc[zero_returns, 'low'])
        else:
            # Fallback to minimum non-zero return
            min_nonzero_return = np.abs(df.loc[df['log_return'] != 0, 'log_return']).min()
            if pd.notnull(min_nonzero_return):
                df.loc[zero_returns, 'log_return'] = min_nonzero_return * np.random.choice([-1, 1], size=zero_returns.sum())
    
    # 3. Calculate multiple volatility measures
    TRADING_HOURS_PER_DAY = 24
    TRADING_DAYS_PER_YEAR = 252
    
    # Calculate realized volatility using different windows
    windows = {
        '1d': 24,           # 1 day
        '3d': 24 * 3,       # 3 days
        '1w': 24 * 7,       # 1 week
        '2w': 24 * 14,      # 2 weeks
        '1m': 24 * 21       # 1 month (21 trading days)
    }
    
    for period, hours in windows.items():
        col_name = f'historical_volatility_{period}'
        df[col_name] = (
            df['log_return']
            .rolling(window=hours, min_periods=max(2, hours//4))
            .std()
            * np.sqrt(TRADING_DAYS_PER_YEAR)  # Annualize using trading days
        )
    
    # Use 21-day volatility as the main measure (industry standard)
    df['historical_volatility'] = df['historical_volatility_1m']
    
    # 4. Create volatility regimes using quantiles
    df['vol_regime'] = pd.qcut(
        df['historical_volatility'].clip(lower=df['historical_volatility'].quantile(0.01)),
        q=3,
        labels=['low', 'medium', 'high']
    )
    
    # 5. Calculate volatility of volatility (vol of vol)
    df['vol_of_vol'] = df['historical_volatility'].rolling(window=24*7).std()
    
    # Print volatility statistics
    print("\nVolatility Statistics (annualized):")
    vol_cols = [col for col in df.columns if col.startswith('historical_volatility')]
    for col in vol_cols:
        print(f"\n{col}:")
        print(df[col].describe())
    
    print("\nVolatility Regime Distribution:")
    print(df['vol_regime'].value_counts(normalize=True))
    
    return df

def create_features(df):
    """
    Create engineered features for the model with industry best practices
    """
    print("Engineering features...")
    
    # Create a copy to avoid modifying original data
    df = df.copy()
    
    # Print data quality information
    print("\nData Quality Statistics:")
    print(f"Total rows: {len(df)}")
    print(f"Zero volatility values: {(df['historical_volatility'] == 0).sum()}")
    print(f"Null values: {df['historical_volatility'].isnull().sum()}")
    
    # Drop non-essential columns
    columns_to_drop = ['timestamp', 'instrument_id', 'expiry_date', 'source_x', 'source_y']
    df = df.drop([col for col in columns_to_drop if col in df.columns], axis=1)
    
    # Convert categorical columns to numeric
    if 'option_type' in df.columns:
        df['option_type'] = df['option_type'].map({'call': 1, 'put': 0})
    
    if 'is_active' in df.columns:
        df['is_active'] = df['is_active'].astype(int)
    
    try:
        # 1. Calculate multiple volatility windows
        windows = {
            '1d': 24,           # 1 day
            '3d': 24 * 3,       # 3 days
            '1w': 24 * 7,       # 1 week
            '2w': 24 * 14,      # 2 weeks
            '1m': 24 * 21       # 1 month (21 trading days)
        }
        
        for period, hours in windows.items():
            col_name = f'historical_volatility_{period}'
            df[col_name] = (
                df['log_return']
                .rolling(window=hours, min_periods=max(2, hours//4))
                .std()
                * np.sqrt(252)  # Annualize using trading days
            )
        
        # 2. Create volatility regimes first, handling duplicates and NaN values
        # First, create a mask for zero volatility
        zero_vol_mask = df['historical_volatility'] == 0
        
        # Initialize vol_regime with zeros (for zero volatility)
        df['vol_regime'] = 0
        
        # For non-zero volatility values, create regimes
        non_zero_vol = df.loc[~zero_vol_mask, 'historical_volatility']
        if len(non_zero_vol) > 0:
            # Fill NaN values with median before creating quantiles
            non_zero_vol = non_zero_vol.fillna(non_zero_vol.median())
            
            # Create quantiles for non-zero values
            df.loc[~zero_vol_mask, 'vol_regime'] = pd.qcut(
                non_zero_vol,
                q=2,  # Split non-zero values into 2 groups (making 3 total with zero)
                labels=[1, 2],  # 0 is already assigned to zero volatility
                duplicates='drop'
            ).astype(int)
        
        print("\nVolatility Regime Distribution:")
        print(df['vol_regime'].value_counts(normalize=True))
        
        # 3. Price-based features
        df['log_moneyness'] = np.log(df['moneyness'].clip(lower=1e-10))
        df['log_strike'] = np.log(df['strike_price'].clip(lower=1e-10))
        df['price_strike_ratio'] = df['option_price_usd'] / df['strike_price'].clip(lower=1e-10)
        
        # 4. Time decay features (industry standard)
        df['sqrt_T'] = np.sqrt(df['T'].clip(lower=0))
        df['log_T'] = np.log(df['T'].clip(lower=1e-10))
        
        # 5. Volatility features
        df['vol_time_ratio'] = df['historical_volatility'] * df['T']
        df['moneyness_vol'] = df['moneyness'] * df['historical_volatility']
        df['vol_price_ratio'] = df['option_price_usd'] / (df['historical_volatility'] + 1e-8)
        
        # 6. Greeks interactions (industry standard)
        df['delta_gamma'] = df['delta'] * df['gamma']
        df['delta_vega'] = df['delta'] * df['vega']
        df['gamma_theta'] = df['gamma'] * df['theta']
        
        # 7. ATM-specific features
        df['atm_distance'] = abs(df['moneyness'] - 1.0)
        df['is_atm'] = (df['atm_distance'] < 0.05).astype(int)
        
        # 8. Volatility regime features
        df['vol_regime_encoded'] = df['vol_regime']  # Already encoded as 0, 1, 2
        
        # 9. Market dynamics
        df['normalized_volume'] = np.log1p(df['volume'])
        
        # 10. Time-based features
        df['time_decay'] = np.exp(-df['T'])
        
        # 11. Volatility term structure
        df['vol_term_structure'] = df['historical_volatility_1m'] / (df['historical_volatility_1d'] + 1e-8)
        
        # 12. Volatility regime interactions
        df['vol_regime_moneyness'] = df['vol_regime_encoded'] * df['moneyness']
        df['vol_regime_time'] = df['vol_regime_encoded'] * df['T']
        
        # Fill NaN values in volatility columns
        vol_cols = [col for col in df.columns if col.startswith('historical_volatility')]
        for col in vol_cols:
            df[col] = df[col].fillna(method='bfill')
        
    except Exception as e:
        print(f"Error during feature creation: {str(e)}")
        raise
    
    # Print feature statistics
    print("\nFeature Statistics:")
    print(df.describe())
    
    return df

def select_features(X, y, feature_names, min_features=10, max_features=30):
    """
    Select features using Random Forest importance and correlation analysis with cross-validation
    
    Parameters:
    -----------
    X : pandas DataFrame
        Feature matrix
    y : pandas Series
        Target variable
    feature_names : list
        List of feature names
    min_features : int, default=10
        Minimum number of features to select
    max_features : int, default=30
        Maximum number of features to select
    """
    print("\nPerforming feature selection...")
    
    # Define essential features that must be kept
    essential_features = [
        'T', 'moneyness', 'historical_volatility', 'option_type',
        'delta', 'gamma', 'vega', 'theta'
    ]
    
    # Verify all essential features are present
    missing_essential = [f for f in essential_features if f not in X.columns]
    if missing_essential:
        raise ValueError(f"Missing essential features: {missing_essential}")
    
    # 1. Calculate feature importance using Random Forest with cross-validation
    rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    cv_scores = cross_val_score(rf, X, y, cv=5, scoring='neg_mean_squared_error')
    print(f"Cross-validation RMSE: {np.sqrt(-cv_scores.mean()):.4f} (+/- {np.sqrt(-cv_scores.std()):.4f})")
    
    # Fit the model to get feature importances
    rf.fit(X, y)
    importance = pd.DataFrame({
        'Feature': X.columns,
        'Importance': rf.feature_importances_
    }).sort_values('Importance', ascending=False)
    
    # 2. Calculate correlation matrix
    corr_matrix = X.corr().abs()
    
    # 3. Select features based on importance and correlation
    selected_features = essential_features.copy()  # Start with essential features
    dropped_features = []
    
    # Add more features based on importance and correlation
    for idx, row in importance.iterrows():
        feature = row['Feature']
        if feature in selected_features:
            continue
            
        if len(selected_features) >= max_features:
            dropped_features.append(feature)
            continue
            
        # Check correlation with already selected features
        max_corr = corr_matrix.loc[feature, selected_features].max()
        if max_corr < 0.7:  # Lower correlation threshold for better feature diversity
            selected_features.append(feature)
        else:
            dropped_features.append(feature)
    
    # Ensure we have at least min_features
    if len(selected_features) < min_features:
        remaining_features = [f for f in X.columns if f not in selected_features]
        additional_features = remaining_features[:min_features - len(selected_features)]
        selected_features.extend(additional_features)
        dropped_features = [f for f in dropped_features if f not in additional_features]
    
    # 4. Validate selection with cross-validation
    X_selected = X[selected_features]
    cv_scores_selected = cross_val_score(rf, X_selected, y, cv=5, scoring='neg_mean_squared_error')
    print(f"\nCross-validation RMSE after feature selection: {np.sqrt(-cv_scores_selected.mean()):.4f} (+/- {np.sqrt(-cv_scores_selected.std()):.4f})")
    
    print(f"\nSelected {len(selected_features)} features:")
    print("Essential features (always kept):")
    for f in essential_features:
        print(f"  - {f}")
    print("\nAdditional selected features:")
    for f in [f for f in selected_features if f not in essential_features]:
        print(f"  - {f}")
    print(f"\nDropped {len(dropped_features)} features:")
    print(dropped_features)
    
    # 5. Print feature importance for selected features
    print("\nFeature Importance for Selected Features:")
    importance_selected = importance[importance['Feature'].isin(selected_features)]
    print(importance_selected)
    
    return selected_features

def tune_hyperparameters(X_train, y_train, X_val, y_val):
    """
    Tune Random Forest hyperparameters using industry best practices
    """
    print("\nTuning Random Forest hyperparameters...")
    
    # Define the parameter space with industry-standard values
    param_space = {
        'n_estimators': [100, 200, 300],  # Number of trees
        'max_depth': [5, 8, 10, 12],      # Tree depth
        'min_samples_split': [5, 10, 15], # Minimum samples required to split
        'min_samples_leaf': [4, 6, 8],    # Minimum samples required in leaf
        'max_features': ['sqrt', 'log2'],  # Number of features to consider for split
        'bootstrap': [True],              # Bootstrap samples
        'ccp_alpha': [0.0, 0.01, 0.02]    # Cost complexity pruning
    }
    
    # Create base model with early stopping
    rf = RandomForestRegressor(
        random_state=42,
        n_jobs=-1,
        oob_score=True,  # Enable out-of-bag score
        verbose=1
    )
    
    # Setup the randomized search with cross-validation
    rf_random = RandomizedSearchCV(
        estimator=rf,
        param_distributions=param_space,
        n_iter=30,
        cv=TimeSeriesSplit(n_splits=3),
        scoring='neg_mean_squared_error',
        verbose=1,
        random_state=42,
        n_jobs=-1,
        return_train_score=True
    )
    
    # Fit the random search
    rf_random.fit(X_train, y_train)
    
    # Print best parameters and scores
    print("\nBest hyperparameters:")
    for param, value in rf_random.best_params_.items():
        print(f"  {param}: {value}")
    
    print("\nCross-validation scores:")
    print(f"Mean train score: {-rf_random.cv_results_['mean_train_score'].mean():.4f}")
    print(f"Mean validation score: {-rf_random.cv_results_['mean_test_score'].mean():.4f}")
    
    # Evaluate on validation set
    val_pred = rf_random.predict(X_val)
    val_rmse = np.sqrt(mean_squared_error(y_val, val_pred))
    val_r2 = r2_score(y_val, val_pred)
    
    print(f"\nValidation RMSE: {val_rmse:.4f}")
    print(f"Validation R²: {val_r2:.4f}")
    
    return rf_random.best_params_

def train_model(X, y, params, is_atm=False):
    """
    Train a Random Forest model with industry best practices
    """
    print(f"\nTraining {'ATM' if is_atm else 'non-ATM'} Random Forest model...")
    
    # Create model with the tuned parameters
    model = RandomForestRegressor(
        **params,
        random_state=42,
        n_jobs=-1,
        oob_score=True,  # Enable out-of-bag score
        verbose=1
    )
    
    # Create time-based sample weights (more weight to recent data)
    time_weights = np.exp(-0.5 * X['T'].values)
    
    # Train the model
    model.fit(X, y, sample_weight=time_weights)
    
    # Print out-of-bag score
    print(f"Out-of-bag score: {model.oob_score_:.4f}")
    
    print(f"{'ATM' if is_atm else 'non-ATM'} model trained successfully.")
    
    return model

def evaluate_model(model, X_test, y_test, feature_names):
    """
    Enhanced model evaluation with industry-standard metrics
    """
    print("\nEvaluating model performance...")
    
    # Make predictions
    y_pred = model.predict(X_test)
    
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
    
    # Create evaluation plots
    fig = plt.figure(figsize=(20, 15))
    
    # 1. Predicted vs Actual
    ax1 = plt.subplot(221)
    plt.scatter(y_test, y_pred, alpha=0.5)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    plt.xlabel('Actual Implied Volatility')
    plt.ylabel('Predicted Implied Volatility')
    plt.title('Predicted vs Actual Values')
    
    # 2. Residuals Plot
    residuals = y_test - y_pred
    ax2 = plt.subplot(222)
    plt.scatter(y_pred, residuals, alpha=0.5)
    plt.axhline(y=0, color='r', linestyle='--')
    plt.xlabel('Predicted Values')
    plt.ylabel('Residuals')
    plt.title('Residuals vs Predicted Values')
    
    # 3. Feature Importance
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': model.feature_importances_
    })
    importance_df = importance_df.sort_values('Importance', ascending=True)
    
    ax3 = plt.subplot(223)
    plt.barh(importance_df.tail(15)['Feature'], importance_df.tail(15)['Importance'])
    plt.title('Top 15 Feature Importance')
    
    # 4. Residuals Distribution
    ax4 = plt.subplot(224)
    plt.hist(residuals, bins=50, density=True)
    plt.title('Distribution of Residuals')
    
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'random_forest_evaluation.png'))
    plt.close()
    
    # Save metrics and feature importance
    metrics = {
        'rmse': rmse,
        'r2': r2,
        'mae': mae,
        'mape': mape
    }
    
    importance_df['Importance_Percentage'] = importance_df['Importance'] / importance_df['Importance'].sum() * 100
    importance_df = importance_df.sort_values('Importance', ascending=False)
    importance_df.to_csv(os.path.join(PLOTS_DIR, 'random_forest_feature_importance.csv'), index=False)
    
    return metrics

def analyze_permutation_importance(model, X_test, y_test, feature_names):
    """
    Analyze permutation feature importance for model interpretability
    """
    print("\nCalculating permutation importance...")
    
    from sklearn.inspection import permutation_importance
    
    # Calculate permutation importance
    perm_importance = permutation_importance(
        model, X_test, y_test, 
        n_repeats=10, 
        random_state=42,
        n_jobs=-1
    )
    
    # Create dataframe with results
    perm_imp_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance_Mean': perm_importance.importances_mean,
        'Importance_Std': perm_importance.importances_std
    })
    
    # Sort by importance
    perm_imp_df = perm_imp_df.sort_values('Importance_Mean', ascending=False)
    
    # Plot top features
    plt.figure(figsize=(12, 8))
    top_features = perm_imp_df.head(15)
    sns.barplot(
        x='Importance_Mean',
        y='Feature',
        data=top_features,
        xerr=top_features['Importance_Std']
    )
    plt.title('Permutation Feature Importance (top 15)')
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'random_forest_permutation_importance.png'))
    plt.close()
    
    # Save results
    perm_imp_df.to_csv(os.path.join(PLOTS_DIR, 'random_forest_permutation_importance.csv'), index=False)
    
    print("Top 5 features by permutation importance:")
    for _, row in perm_imp_df.head(5).iterrows():
        print(f"  {row['Feature']}: {row['Importance_Mean']:.4f} ± {row['Importance_Std']:.4f}")

def main():
    try:
        # Load data
        print("Loading data...")
        train_data_path = os.path.join(os.path.dirname(__file__), "processed_train.csv")
        test_data_path = os.path.join(os.path.dirname(__file__), "processed_test.csv")
        
        train_df = pd.read_csv(train_data_path)
        test_df = pd.read_csv(test_data_path)
        
        # Calculate returns and volatility first
        print("\nCalculating returns and volatility...")
        train_df = calculate_returns_and_volatility(train_df)
        test_df = calculate_returns_and_volatility(test_df)
        
        # Create features
        print("\nCreating features...")
        train_df = create_features(train_df)
        test_df = create_features(test_df)
        
        # Split data into ATM and non-ATM
        train_atm_mask = (abs(train_df['moneyness'] - 1.0) < 0.05)
        test_atm_mask = (abs(test_df['moneyness'] - 1.0) < 0.05)
        
        # Define feature columns
        feature_cols = [
            'spot_close', 'strike_price', 'T', 'historical_volatility',
            'moneyness', 'time_decay', 'vol_time_ratio', 'moneyness_vol',
            'vol_price_ratio', 'vol_regime_encoded', 'atm_distance', 'is_atm',
            'delta', 'gamma', 'vega', 'theta', 'option_type',
            'vol_term_structure', 'vol_regime_moneyness', 'vol_regime_time'
        ]
        
        # Select features for ATM and non-ATM
        X_atm_train = train_df[train_atm_mask][feature_cols]
        y_atm_train = train_df[train_atm_mask]['implied_volatility']
        
        X_non_atm_train = train_df[~train_atm_mask][feature_cols]
        y_non_atm_train = train_df[~train_atm_mask]['implied_volatility']
        
        # Feature selection
        atm_selected_features = select_features(X_atm_train, y_atm_train, feature_cols)
        non_atm_selected_features = select_features(X_non_atm_train, y_non_atm_train, feature_cols)
        
        # Update feature sets
        X_atm_train = X_atm_train[atm_selected_features]
        X_non_atm_train = X_non_atm_train[non_atm_selected_features]
        
        # Create validation splits
        X_atm_train, X_atm_val, y_atm_train, y_atm_val = train_test_split(
            X_atm_train, y_atm_train, test_size=0.2, random_state=42
        )
        
        X_non_atm_train, X_non_atm_val, y_non_atm_train, y_non_atm_val = train_test_split(
            X_non_atm_train, y_non_atm_train, test_size=0.2, random_state=42
        )
        
        # Tune hyperparameters
        print("\nTuning ATM model hyperparameters...")
        atm_params = tune_hyperparameters(X_atm_train, y_atm_train, X_atm_val, y_atm_val)
        
        print("\nTuning non-ATM model hyperparameters...")
        non_atm_params = tune_hyperparameters(X_non_atm_train, y_non_atm_train, X_non_atm_val, y_non_atm_val)
        
        # Train final models
        print("\nTraining final ATM model...")
        atm_model = train_model(X_atm_train, y_atm_train, atm_params, is_atm=True)
        
        print("\nTraining final non-ATM model...")
        non_atm_model = train_model(X_non_atm_train, y_non_atm_train, non_atm_params, is_atm=False)
        
        # Prepare test data
        X_atm_test = test_df[test_atm_mask][atm_selected_features]
        y_atm_test = test_df[test_atm_mask]['implied_volatility']
        
        X_non_atm_test = test_df[~test_atm_mask][non_atm_selected_features]
        y_non_atm_test = test_df[~test_atm_mask]['implied_volatility']
        
        # Evaluate models
        print("\nEvaluating ATM model...")
        atm_metrics = evaluate_model(atm_model, X_atm_test, y_atm_test, atm_selected_features)
        
        print("\nEvaluating non-ATM model...")
        non_atm_metrics = evaluate_model(non_atm_model, X_non_atm_test, y_non_atm_test, non_atm_selected_features)
        
        # Save models and results
        print("\nSaving models and results...")
        joblib.dump(atm_model, os.path.join(MODELS_DIR, 'random_forest_model_atm.joblib'))
        joblib.dump(non_atm_model, os.path.join(MODELS_DIR, 'random_forest_model_non_atm.joblib'))
        
        # Save selected features
        pd.DataFrame({'Feature': atm_selected_features}).to_csv(
            os.path.join(MODELS_DIR, 'atm_selected_features.csv'), index=False
        )
        pd.DataFrame({'Feature': non_atm_selected_features}).to_csv(
            os.path.join(MODELS_DIR, 'non_atm_selected_features.csv'), index=False
        )
        
        print("\nRandom Forest model training completed successfully!")
        
    except Exception as e:
        print(f"Error occurred: {str(e)}")
        raise

if __name__ == "__main__":
    main() 