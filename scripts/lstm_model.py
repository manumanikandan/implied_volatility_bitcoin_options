import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
from sklearn.feature_selection import mutual_info_regression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import os
import logging
from typing import Tuple, Dict, List
from tqdm import tqdm
import time
import gc
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
import xgboost as xgb
import lightgbm as lgb
import shap
import itertools
import random
import joblib
import seaborn as sns
# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration
PLOTS_DIR = "ML Project/plots"
MODELS_DIR = "ML Project/models"
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# Set device and enable GPU optimizations
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if device.type == 'cuda':
    torch.backends.cudnn.benchmark = True
    logger.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
    logger.info(f"CUDA Version: {torch.version.cuda}")
else:
    logger.info("Using CPU")

class TimeSeriesDataset(Dataset):
    """Dataset class that preserves temporal ordering"""
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class SimpleATMVolatilityLSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 32, num_layers: int = 1, dropout: float = 0.2):
        super(SimpleATMVolatilityLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # Feature importance layer
        self.feature_weights = nn.Parameter(torch.ones(input_size))
        
        # Single LSTM layer
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0  # No dropout in single layer
        )
        
        # Layer normalization after LSTM
        self.layer_norm = nn.LayerNorm(hidden_size)
        
        # Fully connected layers
        self.fc1 = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        self.fc2 = nn.Linear(hidden_size, 1)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Apply feature weights
        x = x * self.feature_weights.unsqueeze(0).unsqueeze(0)
        
        # LSTM layer
        lstm_out, _ = self.lstm(x)
        
        # Take the last output and apply layer normalization
        last_output = lstm_out[:, -1, :]
        last_output = self.layer_norm(last_output)
        
        # Fully connected layers
        fc1_out = self.fc1(last_output)
        out = self.fc2(fc1_out)
        
        return out

def create_atm_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create ATM-specific features with sophisticated calculations, excluding any that use current implied volatility as input except for Greek ratios."""
    # logger.info("Creating ATM-specific features...")
    
    # Basic features
    features = df.copy()
    
    # Sort by timestamp to ensure chronological order
    if 'timestamp' in features.columns:
        features = features.sort_values('timestamp')
        
        # Add time-based features
        features['timestamp'] = pd.to_datetime(features['timestamp'])
        features['month'] = features['timestamp'].dt.month
        features['quarter'] = features['timestamp'].dt.quarter
        features['day_of_week'] = features['timestamp'].dt.dayofweek
        
        # Add regime indicators
        # 1. Short-term volatility regime (1-week)
        features['vol_regime_1w'] = features['historical_volatility'].rolling(window=168).mean()
        # 2. Medium-term volatility regime (1-month)
        features['vol_regime_1m'] = features['historical_volatility'].rolling(window=720).mean()
        # 3. Volatility regime change
        features['vol_regime_change'] = features['vol_regime_1w'] / features['vol_regime_1m']
        
        # 4. Time-to-expiry buckets
        features['ttm_bucket'] = pd.cut(
            features['T'] * 365,  # Convert to days
            bins=[0, 90, 180, float('inf')],
            labels=['3m', '6m', '1y']
        )
        
        # 5. Moneyness buckets
        features['moneyness_bucket'] = pd.cut(
            features['moneyness'],
            bins=[0, 0.8, 0.9, 0.95, 1.05, 1.1, 1.2, float('inf')],
            labels=['deep_otm', 'otm', 'near_otm', 'atm', 'near_itm', 'itm', 'deep_itm']
        )
    
    # 1. Price and Strike Features
    features['price_strike_ratio'] = features['spot_close'] / features['strike_price']
    features['price_strike_diff'] = features['spot_close'] - features['strike_price']
    features['price_strike_diff_pct'] = (features['spot_close'] - features['strike_price']) / features['strike_price']
    
    # 2. Volatility Features with Lagged Values
    if 'timestamp' in features.columns:
        for window in [24, 168, 720]:
            features[f'vol_{window}h'] = features['historical_volatility'].rolling(window=window).mean()
            features[f'vol_vol_{window}h'] = features['historical_volatility'].rolling(window=window).std()
            features[f'vol_momentum_{window}h'] = features['historical_volatility'].pct_change(periods=window).fillna(0)
            features[f'vol_accel_{window}h'] = features[f'vol_momentum_{window}h'].pct_change(periods=window).fillna(0)
            for lag in [1, 2, 3]:
                features[f'vol_{window}h_lag_{lag}'] = features[f'vol_{window}h'].shift(lag).bfill()
                features[f'vol_vol_{window}h_lag_{lag}'] = features[f'vol_vol_{window}h'].shift(lag).bfill()
        features['vol_term_structure'] = features['vol_720h'] / features['vol_24h']
        features['vol_term_structure_change'] = features['vol_term_structure'].pct_change().fillna(0)
    
    # 3. Greeks-based Features with Polynomial Terms
    features['delta_abs'] = features['delta'].abs()
    features['delta_squared'] = features['delta'] ** 2
    features['delta_cubed'] = features['delta'] ** 3
    features['delta_gamma_ratio'] = features['delta'] / (features['gamma'] + 1e-6)
    features['gamma_normalized'] = features['gamma'] * features['spot_close'] ** 2
    features['gamma_squared'] = features['gamma'] ** 2
    features['gamma_vega_ratio'] = features['gamma'] / (features['vega'] + 1e-6)
    features['theta_per_day'] = features['theta'] / 365
    features['theta_squared'] = features['theta'] ** 2
    features['theta_vega_ratio'] = features['theta'] / (features['vega'] + 1e-6)
    
    # 4. Time-based Features with Polynomial Terms
    features['sqrt_T'] = np.sqrt(features['T'])
    features['log_T'] = np.log(features['T'])
    features['T_squared'] = features['T'] ** 2
    features['T_cubed'] = features['T'] ** 3
    features['time_decay_rate'] = features['theta'] / (features['T'] + 1e-6)
    
    # 5. ATM-specific Features with Enhanced Interactions
    # Remove only features that use current implied volatility (the target) directly
    # (e.g., atm_vol_ratio, atm_vol_ratio_squared, atm_vol_spread)
    # Keep Greek ratio features
    features['atm_gamma_delta'] = features['gamma'] / (features['delta'].abs() + 1e-6)
    features['atm_vega_delta'] = features['vega'] / (features['delta'].abs() + 1e-6)
    features['atm_theta_delta'] = features['theta'] / (features['delta'].abs() + 1e-6)
    # If you want to use lagged implied volatility, add it here:
    if 'implied_volatility' in features.columns:
        for lag in [1, 2, 3]:
            features[f'implied_volatility_lag_{lag}'] = features['implied_volatility'].shift(lag).bfill()
    
    # 6. Enhanced Interaction Features (no current implied volatility)
    features['vol_time_interaction'] = features['historical_volatility'] * features['sqrt_T']
    features['vol_time_interaction_squared'] = features['vol_time_interaction'] ** 2
    features['delta_vol_interaction'] = features['delta'] * features['historical_volatility']
    features['delta_vol_interaction_squared'] = features['delta_vol_interaction'] ** 2
    features['gamma_vol_interaction'] = features['gamma'] * features['historical_volatility']
    features['gamma_vol_interaction_squared'] = features['gamma_vol_interaction'] ** 2
    
    # 7. Normalized Features with Enhanced Scaling
    price_cols = ['vega', 'theta', 'gamma']
    for col in price_cols:
        features[f'{col}_normalized'] = features[col] / (features['spot_close'] + 1e-6)
        features[f'{col}_normalized_squared'] = features[f'{col}_normalized'] ** 2
    
    # 8. Composite Features with Enhanced Interactions
    features['volatility_risk'] = features['historical_volatility'] * features['vega_normalized']
    features['volatility_risk_squared'] = features['volatility_risk'] ** 2
    features['time_risk'] = features['theta_normalized'] * features['sqrt_T']
    features['time_risk_squared'] = features['time_risk'] ** 2
    features['delta_risk'] = features['delta'] * features['spot_close']
    features['delta_risk_squared'] = features['delta_risk'] ** 2
    
    # 9. Moneyness-based Features with Enhanced Terms
    features['moneyness_squared'] = features['moneyness'] ** 2
    features['moneyness_cubed'] = features['moneyness'] ** 3
    features['moneyness_abs'] = features['moneyness'].abs()
    
    # 10. Cross-feature Interactions (no current implied volatility)
    features['vol_delta_gamma'] = features['historical_volatility'] * features['delta'] * features['gamma']
    features['vol_theta_vega'] = features['historical_volatility'] * features['theta'] * features['vega']
    features['time_delta_gamma'] = features['T'] * features['delta'] * features['gamma']
    features['time_theta_vega'] = features['T'] * features['theta'] * features['vega']
    
    # Drop NaN values and handle infinities
    features = features.dropna()
    features = features.replace([np.inf, -np.inf], 0)
    
    # logger.info(f"Final shape after feature creation: {features.shape}")
    
    return features

def analyze_features(df: pd.DataFrame) -> pd.DataFrame:
    """Analyze and clean features by removing problematic ones"""
    # logger.info("Analyzing features...")
    
    # Get numeric columns only
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    # logger.info(f"Found {len(numeric_cols)} numeric columns")
    
    # Define essential features that should not be removed
    essential_features = {
        'historical_volatility', 'delta', 'gamma', 'vega', 'theta',
        'T', 'moneyness', 'implied_volatility'
    }
    
    # Remove zero variance features from numeric columns only
    zero_var_cols = numeric_cols[df[numeric_cols].std() == 0]
    zero_var_cols = [col for col in zero_var_cols if col not in essential_features]
    if len(zero_var_cols) > 0:
        # logger.info(f"Removing zero variance features: {zero_var_cols}")
        df = df.drop(columns=zero_var_cols)
    
    # Remove highly correlated features from numeric columns only
    corr_matrix = df[numeric_cols].corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    high_corr_cols = [column for column in upper.columns 
                     if any(upper[column] > 0.95) and column not in essential_features]
    if len(high_corr_cols) > 0:
        # logger.info(f"Removing highly correlated features: {high_corr_cols}")
        df = df.drop(columns=high_corr_cols)
    
    # Remove extreme outliers using a more conservative approach
    for col in numeric_cols:
        if col in df.columns and col not in essential_features:  # Don't remove outliers from essential features
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            # Use 3*IQR instead of 1.5*IQR for more conservative outlier removal
            outlier_mask = (df[col] < (Q1 - 3 * IQR)) | (df[col] > (Q3 + 3 * IQR))
            if outlier_mask.any():
                n_outliers = outlier_mask.sum()
                if n_outliers > len(df) * 0.01:  # Only remove if less than 1% of data
                    # logger.info(f"Skipping outlier removal for {col} - too many outliers ({n_outliers})")
                    continue
                # logger.info(f"Removing {n_outliers} extreme outliers from {col}")
                df = df[~outlier_mask]
    
    return df

def select_features(X: pd.DataFrame, y: pd.Series, n_features: int = 20) -> List[str]:
    """Select most important features using mutual information"""
    # logger.info(f"Selecting top {n_features} features...")
    
    # Get numeric columns only
    numeric_cols = X.select_dtypes(include=[np.number]).columns
    
    # Calculate mutual information scores
    mi_scores = mutual_info_regression(X[numeric_cols], y)
    
    # Create a DataFrame of features and their scores
    mi_df = pd.DataFrame({
        'feature': numeric_cols,
        'mi_score': mi_scores
    })
    
    # Sort by mutual information score
    mi_df = mi_df.sort_values('mi_score', ascending=False)
    
    # Select top features
    selected_features = mi_df['feature'].head(n_features).tolist()
    # logger.info(f"Selected {len(selected_features)} features: {selected_features}")
    
    return selected_features

def create_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create meaningful feature interactions"""
    # logger.info("Creating interaction features...")
    
    # Check if required features exist
    required_features = ['historical_volatility', 'delta', 'T', 'moneyness', 'vega', 'theta']
    missing_features = [f for f in required_features if f not in df.columns]
    if missing_features:
        # logger.warning(f"Missing features for interactions: {missing_features}")
        return df
    
    try:
        # Create interactions
        df['vol_delta_interaction'] = df['historical_volatility'] * df['delta']
        df['time_vol_interaction'] = df['T'] * df['historical_volatility']
        df['moneyness_vol_interaction'] = df['moneyness'] * df['historical_volatility']
        
        # Create normalized interactions
        df['vol_delta_norm'] = df['vol_delta_interaction'] / (df['historical_volatility'].std() * df['delta'].std())
        df['time_vol_norm'] = df['time_vol_interaction'] / (df['T'].std() * df['historical_volatility'].std())
        
        # Add more robust interactions
        df['vol_vega_interaction'] = df['historical_volatility'] * df['vega']
        df['theta_time_interaction'] = df['theta'] * df['T']
        
    except Exception as e:
        # logger.warning(f"Error creating some interaction features: {str(e)}")
        pass
    
    return df

def prepare_static_features(df, feature_cols=None, scaler=None, fit=True):
    """Prepare static features with robust scaling and log transforms for heavy-tailed features"""
    # Feature engineering (ATM filter, create features, etc.)
    atm_mask = (abs(df['moneyness'] - 1.0) < 0.05)
    df_atm = df[atm_mask].copy()
    df_atm = create_atm_features(df_atm)

    # --- Save categorical columns before numeric-only processing ---
    categorical_cols = [col for col in ['ttm_bucket', 'moneyness_bucket'] if col in df_atm.columns]
    cat_data = df_atm[categorical_cols].copy() if categorical_cols else None

    # Define features that should be log-transformed
    positive_only_cols = [
        'open', 'high', 'low', 'volume', 'strike_price', 'spot_close',
        'spot_high', 'spot_low', 'spot_volume', 'option_price_usd',
        'delta_risk_squared', 'volatility_risk_squared', 'time_risk_squared'
    ]
    signed_cols = [
        'theta', 'vega', 'delta_risk', 'daily_returns',
        'vol_momentum_24h', 'vol_momentum_168h', 'vol_momentum_720h'
    ]
    for col in positive_only_cols:
        if col in df_atm.columns:
            df_atm[col] = np.log1p(df_atm[col].clip(lower=0))
    for col in signed_cols:
        if col in df_atm.columns:
            df_atm[col] = np.sign(df_atm[col]) * np.log1p(np.abs(df_atm[col]))

    if fit:
        df_atm = analyze_features(df_atm)
        df_atm = create_interaction_features(df_atm)
        feature_cols = [
            col for col in df_atm.columns
            if col != 'implied_volatility' and pd.api.types.is_numeric_dtype(df_atm[col])
        ]
    else:
        df_atm = create_interaction_features(df_atm)
        missing_cols = [col for col in feature_cols if col not in df_atm.columns]
        for col in missing_cols:
            df_atm[col] = 0
        df_atm = df_atm[feature_cols + ['implied_volatility']]

    # --- Re-attach categorical columns ---
    if cat_data is not None:
        # Remove any duplicate columns before concat
        for col in cat_data.columns:
            if col in df_atm.columns and col not in feature_cols:
                df_atm = df_atm.drop(columns=[col])
        df_atm = pd.concat([df_atm.reset_index(drop=True), cat_data.reset_index(drop=True)], axis=1)

    X = df_atm[feature_cols].values
    y = df_atm['implied_volatility'].values

    if fit:
        scaler = RobustScaler(quantile_range=(1, 99))
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = scaler.transform(X)
        X_scaled = np.clip(X_scaled, -3, 3)

    return X_scaled, y, feature_cols, scaler, df_atm

def tune_model(model, param_dist, X, y, n_iter=10, n_splits=3):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    search = RandomizedSearchCV(
        model,
        param_distributions=param_dist,
        n_iter=n_iter,
        scoring='neg_root_mean_squared_error',
        cv=tscv,
        n_jobs=-1,
        random_state=42,
        verbose=0
    )
    search.fit(X, y)
    return search.best_estimator_, search.best_params_, -search.best_score_

def create_lstm_sequences(X, y, lookback=24):
    """Create rolling window sequences for LSTM input."""
    n_samples = X.shape[0] - lookback + 1
    if n_samples <= 0:
        return np.empty((0, lookback, X.shape[1])), np.empty((0,))
    X_seq = np.zeros((n_samples, lookback, X.shape[1]))
    y_seq = np.zeros(n_samples)
    for i in range(n_samples):
        X_seq[i] = X[i:i+lookback]
        y_seq[i] = y[i+lookback-1]
    return X_seq, y_seq

def train_lstm_model(X_train_seq, y_train_seq, X_val_seq, y_val_seq, input_size, device, epochs=15, batch_size=64):
    model = SimpleATMVolatilityLSTM(input_size=input_size, hidden_size=32, num_layers=1, dropout=0.2).to(device)
    train_dataset = TimeSeriesDataset(X_train_seq, y_train_seq)
    val_dataset = TimeSeriesDataset(X_val_seq, y_val_seq)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    best_val_rmse = float('inf')
    best_model_state = None
    for epoch in range(epochs):
        model.train()
        train_losses = []
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            out = model(X_batch)
            loss = criterion(out.squeeze(), y_batch)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
        model.eval()
        val_preds = []
        val_targets = []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                out = model(X_batch)
                val_preds.append(out.squeeze().cpu().numpy())
                val_targets.append(y_batch.cpu().numpy())
        val_preds = np.concatenate(val_preds)
        val_targets = np.concatenate(val_targets)
        val_rmse = np.sqrt(mean_squared_error(val_targets, val_preds))
        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_model_state = model.state_dict()
        if (epoch+1) % 5 == 0 or epoch == 0:
            print(f"LSTM Epoch {epoch+1}/{epochs} - Train Loss: {np.mean(train_losses):.4f} - Val RMSE: {val_rmse:.4f}")
    # Load best model
    model.load_state_dict(best_model_state)
    return model

def evaluate_lstm_model(model, X_seq, y_seq, device):
    dataset = TimeSeriesDataset(X_seq, y_seq)
    loader = DataLoader(dataset, batch_size=128, shuffle=False)
    model.eval()
    preds = []
    targets = []
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            out = model(X_batch)
            preds.append(out.squeeze().cpu().numpy())
            targets.append(y_batch.cpu().numpy())
    preds = np.concatenate(preds)
    targets = np.concatenate(targets)
    rmse = np.sqrt(mean_squared_error(targets, preds))
    r2 = r2_score(targets, preds)
    return rmse, r2

def run_one_lstm_trial(X_lstm_train, y_lstm_train, X_lstm_val, y_lstm_val, input_size, hidden_size, dropout, lr, batch_size, device, max_epochs=15, patience=3, seed=42):
    # Set seeds for reproducibility
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = SimpleATMVolatilityLSTM(input_size=input_size, hidden_size=hidden_size, num_layers=1, dropout=dropout).to(device)
    train_dataset = TimeSeriesDataset(X_lstm_train, y_lstm_train)
    val_dataset = TimeSeriesDataset(X_lstm_val, y_lstm_val)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    best_val_rmse = float('inf')
    best_model_state = None
    epochs_no_improve = 0
    for epoch in range(max_epochs):
        model.train()
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            out = model(X_batch)
            loss = criterion(out.squeeze(), y_batch)
            loss.backward()
            optimizer.step()
        # Validation
        model.eval()
        val_preds = []
        val_targets = []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                out = model(X_batch)
                val_preds.append(out.squeeze().cpu().numpy())
                val_targets.append(y_batch.cpu().numpy())
        val_preds = np.concatenate(val_preds)
        val_targets = np.concatenate(val_targets)
        val_rmse = np.sqrt(mean_squared_error(val_targets, val_preds))
        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_model_state = model.state_dict()
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
        if epochs_no_improve >= patience:
            break
    # Load best model
    model.load_state_dict(best_model_state)
    # Clear GPU memory
    del train_loader, val_loader, train_dataset, val_dataset
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return best_val_rmse, best_model_state

def main():
    logger.info("Loading data...")
    df = pd.read_csv("processed_train.csv")
    df = df.sort_values('timestamp')
    
    # Print time period analysis
    print("\nTime Period Analysis:")
    print("Train set:", df['timestamp'].min(), "to", df['timestamp'].max())
    
    # Create time-based splits for validation
    n = len(df)
    train_size = int(0.7 * n)
    val_size = int(0.15 * n)
    
    # Use sliding window for validation
    n_windows = 5
    window_size = val_size
    step_size = (n - train_size - window_size) // (n_windows - 1)
    
    # Store validation results
    val_results = []
    
    for i in range(n_windows):
        # Calculate window boundaries
        val_start = train_size + i * step_size
        val_end = val_start + window_size
        
        # Create splits
        train_df = df.iloc[:val_start]
        val_df = df.iloc[val_start:val_end]
        
        print(f"\nValidation Window {i+1}:")
        print(f"Train: {train_df['timestamp'].min()} to {train_df['timestamp'].max()}")
        print(f"Val: {val_df['timestamp'].min()} to {val_df['timestamp'].max()}")
        
        # Prepare features for this window
        X_train, y_train, feature_cols, scaler, train_df_atm = prepare_static_features(train_df, fit=True)
        X_val, y_val, _, _, val_df_atm = prepare_static_features(val_df, feature_cols, scaler, fit=False)

        # Remove rows with NaN or inf in X or y for training
        valid_idx = (
            np.isfinite(X_train).all(axis=1) &
            np.isfinite(y_train)
        )
        X_train_clean = X_train[valid_idx]
        y_train_clean = y_train[valid_idx]

        # Remove rows with NaN or inf in X or y for validation
        valid_idx_val = (
            np.isfinite(X_val).all(axis=1) &
            np.isfinite(y_val)
        )
        X_val_clean = X_val[valid_idx_val]
        y_val_clean = y_val[valid_idx_val]

        if len(y_train_clean) == 0 or len(y_val_clean) == 0:
            print(f"Skipping window {i+1}: no valid data after cleaning.")
            continue
        
        # Train XGBoost
        xgb_model = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1,
            reg_lambda=1,
            random_state=42
        )
        xgb_model.fit(X_train_clean, y_train_clean)
        y_pred_xgb = xgb_model.predict(X_val_clean)
        rmse_xgb = np.sqrt(mean_squared_error(y_val_clean, y_pred_xgb))
        r2_xgb = r2_score(y_val_clean, y_pred_xgb)

        # Train LightGBM
        lgb_model = lgb.LGBMRegressor(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1,
            reg_lambda=1,
            random_state=42,
            verbose=-1
        )
        lgb_model.fit(X_train_clean, y_train_clean)
        y_pred_lgb = lgb_model.predict(X_val_clean)
        rmse_lgb = np.sqrt(mean_squared_error(y_val_clean, y_pred_lgb))
        r2_lgb = r2_score(y_val_clean, y_pred_lgb)

        val_results.append({
            'window': i+1,
            'rmse_xgb': rmse_xgb,
            'r2_xgb': r2_xgb,
            'rmse_lgb': rmse_lgb,
            'r2_lgb': r2_lgb,
            'train_end': train_df['timestamp'].max(),
            'val_start': val_df['timestamp'].min(),
            'val_end': val_df['timestamp'].max()
        })
        print(f"Window {i+1} XGBoost RMSE: {rmse_xgb:.4f}, R²: {r2_xgb:.4f} | LightGBM RMSE: {rmse_lgb:.4f}, R²: {r2_lgb:.4f}")
    
    # Print validation results summary
    print("\nValidation Results Summary:")
    val_df = pd.DataFrame(val_results)
    print(val_df)
    
    # Train final model on all training data
    print("\nTraining final model...")
    train_df = df.iloc[:train_size]
    test_df = df.iloc[train_size:]
    
    X_train, y_train, feature_cols, scaler, train_df_atm = prepare_static_features(train_df, fit=True)
    X_test, y_test, _, _, test_df_atm = prepare_static_features(test_df, feature_cols, scaler, fit=False)
    
    # Train stratified models by TTM bucket
    ttm_buckets = ['3m', '6m', '1y']
    models_xgb = {}
    models_lgb = {}
    best_params_xgb = {}
    best_params_lgb = {}
    for bucket in ttm_buckets:
        print(f"\nTuning models for {bucket} bucket...")
        train_mask = train_df_atm['ttm_bucket'] == bucket
        if train_mask.sum() > 0:
            X_train_bucket = X_train[train_mask]
            y_train_bucket = y_train[train_mask]
            valid_idx = (
                np.isfinite(X_train_bucket).all(axis=1) &
                np.isfinite(y_train_bucket)
            )
            X_train_bucket = X_train_bucket[valid_idx]
            y_train_bucket = y_train_bucket[valid_idx]
            if len(y_train_bucket) == 0:
                print(f"Skipping {bucket} bucket: no valid training data after cleaning.")
                continue
            # XGBoost param grid
            param_dist_xgb = {
                'n_estimators': [100, 200, 300],
                'max_depth': [3, 4, 5, 6],
                'learning_rate': [0.01, 0.05, 0.1],
                'subsample': [0.7, 0.8, 0.9],
                'colsample_bytree': [0.7, 0.8, 0.9],
                'reg_alpha': [0, 0.5, 1],
                'reg_lambda': [1, 2, 3]
            }
            xgb_model = xgb.XGBRegressor(random_state=42)
            best_xgb, best_xgb_params, best_xgb_rmse = tune_model(xgb_model, param_dist_xgb, X_train_bucket, y_train_bucket)
            print(f"Best XGBoost params for {bucket}: {best_xgb_params}, CV RMSE: {best_xgb_rmse:.4f}")
            models_xgb[bucket] = best_xgb
            best_params_xgb[bucket] = best_xgb_params
            # LightGBM param grid
            param_dist_lgb = {
                'n_estimators': [100, 200, 300],
                'max_depth': [3, 4, 5, 6],
                'learning_rate': [0.01, 0.05, 0.1],
                'subsample': [0.7, 0.8, 0.9],
                'colsample_bytree': [0.7, 0.8, 0.9],
                'reg_alpha': [0, 0.5, 1],
                'reg_lambda': [1, 2, 3]
            }
            lgb_model = lgb.LGBMRegressor(random_state=42, verbose=-1)
            best_lgb, best_lgb_params, best_lgb_rmse = tune_model(lgb_model, param_dist_lgb, X_train_bucket, y_train_bucket)
            print(f"Best LightGBM params for {bucket}: {best_lgb_params}, CV RMSE: {best_lgb_rmse:.4f}")
            models_lgb[bucket] = best_lgb
            best_params_lgb[bucket] = best_lgb_params
            # Evaluate on test slice
            test_mask = test_df_atm['ttm_bucket'] == bucket
            if test_mask.sum() > 0:
                X_test_bucket = X_test[test_mask]
                y_test_bucket = y_test[test_mask]
                valid_idx = (
                    np.isfinite(X_test_bucket).all(axis=1) &
                    np.isfinite(y_test_bucket)
                )
                X_test_bucket = X_test_bucket[valid_idx]
                y_test_bucket = y_test_bucket[valid_idx]
                if len(y_test_bucket) == 0:
                    print(f"Skipping {bucket} bucket: no valid test data after cleaning.")
                    continue
                # XGBoost
                y_pred_xgb = best_xgb.predict(X_test_bucket)
                rmse_xgb = np.sqrt(mean_squared_error(y_test_bucket, y_pred_xgb))
                r2_xgb = r2_score(y_test_bucket, y_pred_xgb)
                # LightGBM
                y_pred_lgb = best_lgb.predict(X_test_bucket)
                rmse_lgb = np.sqrt(mean_squared_error(y_test_bucket, y_pred_lgb))
                r2_lgb = r2_score(y_test_bucket, y_pred_lgb)
                print(f"{bucket} bucket XGBoost RMSE: {rmse_xgb:.4f}, R²: {r2_xgb:.4f} | LightGBM RMSE: {rmse_lgb:.4f}, R²: {r2_lgb:.4f}")
    
    # External validation
    print("\n--- External Validation on processed_test.csv ---")
    df_test_external = pd.read_csv('processed_test.csv')
    df_test_external = df_test_external.sort_values('timestamp')
    print("External set:", df_test_external['timestamp'].min(), "to", df_test_external['timestamp'].max())
    X_test_external, y_test_external, _, _, test_external_df_atm = prepare_static_features(
        df_test_external, feature_cols, scaler, fit=False
    )
    print("\nExternal Validation by TTM Bucket:")
    for bucket in ttm_buckets:
        bucket_mask = test_external_df_atm['ttm_bucket'] == bucket
        if bucket_mask.sum() > 0:
            X_bucket = X_test_external[bucket_mask]
            y_bucket = y_test_external[bucket_mask]
            valid_idx = (
                np.isfinite(X_bucket).all(axis=1) &
                np.isfinite(y_bucket)
            )
            X_bucket = X_bucket[valid_idx]
            y_bucket = y_bucket[valid_idx]
            if len(y_bucket) == 0:
                print(f"Skipping {bucket} bucket: no valid external test data after cleaning.")
                continue
            # XGBoost
            if bucket in models_xgb:
                y_pred_xgb = models_xgb[bucket].predict(X_bucket)
                rmse_xgb = np.sqrt(mean_squared_error(y_bucket, y_pred_xgb))
                r2_xgb = r2_score(y_bucket, y_pred_xgb)
            else:
                rmse_xgb = r2_xgb = float('nan')
            # LightGBM
            if bucket in models_lgb:
                y_pred_lgb = models_lgb[bucket].predict(X_bucket)
                rmse_lgb = np.sqrt(mean_squared_error(y_bucket, y_pred_lgb))
                r2_lgb = r2_score(y_bucket, y_pred_lgb)
            else:
                rmse_lgb = r2_lgb = float('nan')
            print(f"{bucket} bucket [External] XGBoost RMSE: {rmse_xgb:.4f}, R²: {r2_xgb:.4f} | LightGBM RMSE: {rmse_lgb:.4f}, R²: {r2_lgb:.4f}")
    
    # Feature drift diagnostics
    print("\n--- Feature Drift Diagnostics (Train vs External Test, SCALED) ---")
    print(f"{'Feature':<25} {'Train Mean':>12} {'Train Std':>12} {'External Mean':>15} {'External Std':>15}")
    for col in feature_cols[:10]:
        train_vals = X_train[:, feature_cols.index(col)]
        ext_vals = X_test_external[:, feature_cols.index(col)]
        print(f"{col:<25} {np.mean(train_vals):12.4f} {np.std(train_vals):12.4f} {np.mean(ext_vals):15.4f} {np.std(ext_vals):15.4f}")
        plt.figure(figsize=(6,3))
        plt.hist(train_vals, bins=50, alpha=0.5, label='Train (scaled)')
        plt.hist(ext_vals, bins=50, alpha=0.5, label='External (scaled)')
        plt.title(f'Distribution of {col} (scaled)')
        plt.legend()
        plt.tight_layout()
        plt.savefig(f'feature_drift_{col}_scaled.png')
    plt.close()
    
    # --- LSTM Integration ---
    lookback = 24
    print("\nPreparing LSTM sequences (24-hour lookback)...")
    # Use MinMaxScaler for LSTM features
    lstm_scaler = MinMaxScaler(feature_range=(-1, 1))
    X_train_lstm = lstm_scaler.fit_transform(X_train)
    X_test_lstm = lstm_scaler.transform(X_test)
    # Fill or drop any remaining NaNs after scaling
    X_train_lstm = pd.DataFrame(X_train_lstm).fillna(method='ffill').fillna(method='bfill').values
    X_test_lstm = pd.DataFrame(X_test_lstm).fillna(method='ffill').fillna(method='bfill').values
    y_train_lstm = pd.Series(y_train).fillna(method='ffill').fillna(method='bfill').values
    y_test_lstm = pd.Series(y_test).fillna(method='ffill').fillna(method='bfill').values
    # Create LSTM sequences
    X_train_seq, y_train_seq = create_lstm_sequences(X_train_lstm, y_train_lstm, lookback)
    X_test_seq, y_test_seq = create_lstm_sequences(X_test_lstm, y_test_lstm, lookback)
    # Filter out any sequences with NaN or inf
    valid_train = np.isfinite(y_train_seq) & np.all(np.isfinite(X_train_seq), axis=(1,2))
    X_train_seq, y_train_seq = X_train_seq[valid_train], y_train_seq[valid_train]
    valid_test = np.isfinite(y_test_seq) & np.all(np.isfinite(X_test_seq), axis=(1,2))
    X_test_seq, y_test_seq = X_test_seq[valid_test], y_test_seq[valid_test]
    # For validation, use the last window from training as validation (or split X_train_seq)
    val_split = int(0.8 * len(X_train_seq))
    X_lstm_train, y_lstm_train = X_train_seq[:val_split], y_train_seq[:val_split]
    X_lstm_val, y_lstm_val = X_train_seq[val_split:], y_train_seq[val_split:]
    if len(X_lstm_train) > 0 and len(X_lstm_val) > 0:
        print("\nTraining LSTM model...")
        lstm_model = train_lstm_model(X_lstm_train, y_lstm_train, X_lstm_val, y_lstm_val, input_size=X_train.shape[1], device=device, epochs=15, batch_size=64)
        print("Evaluating LSTM on test set...")
        lstm_rmse, lstm_r2 = evaluate_lstm_model(lstm_model, X_test_seq, y_test_seq, device)
        print(f"LSTM Test RMSE: {lstm_rmse:.4f}, R²: {lstm_r2:.4f}")
    else:
        print("Not enough data for LSTM training/validation.")

    # --- LSTM Random Search Tuning ---
    print("\nLSTM Random Search Tuning (lookback, hidden size, dropout, lr, batch size)...")
    lookback_choices = [24, 48, 72]
    hidden_size_choices = [32, 64, 128]
    dropout_choices = [0.1, 0.2, 0.3]
    lr_choices = [1e-3, 5e-4, 1e-4]
    batch_size_choices = [32, 64, 128]
    n_trials = 8  # Number of random configs to try
    param_grid = list(itertools.product(lookback_choices, hidden_size_choices, dropout_choices, lr_choices, batch_size_choices))
    random.shuffle(param_grid)
    best_val_rmse = float('inf')
    best_config = None
    best_model = None
    for i, (lookback, hidden_size, dropout, lr, batch_size) in enumerate(param_grid[:n_trials]):
        print(f"\nTrial {i+1}/{n_trials}: lookback={lookback}, hidden_size={hidden_size}, dropout={dropout}, lr={lr}, batch_size={batch_size}")
        # Prepare sequences for this config
        X_train_seq, y_train_seq = create_lstm_sequences(X_train_lstm, y_train_lstm, lookback)
        valid_train = np.isfinite(y_train_seq) & np.all(np.isfinite(X_train_seq), axis=(1,2))
        X_train_seq, y_train_seq = X_train_seq[valid_train], y_train_seq[valid_train]
        val_split = int(0.8 * len(X_train_seq))
        X_lstm_train, y_lstm_train = X_train_seq[:val_split], y_train_seq[:val_split]
        X_lstm_val, y_lstm_val = X_train_seq[val_split:], y_train_seq[val_split:]
        if len(X_lstm_train) == 0 or len(X_lstm_val) == 0:
            print("Not enough data for this config, skipping.")
            continue
        val_rmse, model_state = run_one_lstm_trial(
            X_lstm_train, y_lstm_train, X_lstm_val, y_lstm_val,
            input_size=X_train.shape[1], hidden_size=hidden_size, dropout=dropout,
            lr=lr, batch_size=batch_size, device=device, max_epochs=15, patience=3, seed=42)
        print(f"Validation RMSE for this config: {val_rmse:.4f}")
        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_config = (lookback, hidden_size, dropout, lr, batch_size)
            best_model = SimpleATMVolatilityLSTM(input_size=X_train.shape[1], hidden_size=hidden_size, num_layers=1, dropout=dropout).to(device)
            best_model.load_state_dict(model_state)
    if best_config is not None:
        print(f"\nBest LSTM config: lookback={best_config[0]}, hidden_size={best_config[1]}, dropout={best_config[2]}, lr={best_config[3]}, batch_size={best_config[4]} (Val RMSE: {best_val_rmse:.4f})")
        # Evaluate on test set for this config
        lookback, hidden_size, dropout, lr, batch_size = best_config
        X_test_seq, y_test_seq = create_lstm_sequences(X_test_lstm, y_test_lstm, lookback)
        valid_test = np.isfinite(y_test_seq) & np.all(np.isfinite(X_test_seq), axis=(1,2))
        X_test_seq, y_test_seq = X_test_seq[valid_test], y_test_seq[valid_test]
        lstm_rmse, lstm_r2 = evaluate_lstm_model(best_model, X_test_seq, y_test_seq, device)
        print(f"Best LSTM Test RMSE: {lstm_rmse:.4f}, R²: {lstm_r2:.4f}")
    else:
        print("No valid LSTM config found.")

    # --- External Validation for Best LSTM ---
    if best_model is not None and best_config is not None:
        print("\n--- External Validation for Best LSTM ---")
        df_ext = pd.read_csv("processed_test.csv").sort_values("timestamp")
        X_ext, y_ext = prepare_static_features(df_ext, feature_cols, scaler, fit=False)[:2]
        # Use the same MinMaxScaler as for LSTM training
        lstm_scaler = MinMaxScaler(feature_range=(-1, 1))
        lstm_scaler.fit(X_train)  # X_train from earlier in main()
        X_ext_scaled = lstm_scaler.transform(X_ext)
        X_ext_scaled = pd.DataFrame(X_ext_scaled).ffill().bfill().values
        y_ext = pd.Series(y_ext).ffill().bfill().values
        lookback, hidden_size, dropout, lr, batch_size = best_config
        X_ext_seq, y_ext_seq = create_lstm_sequences(X_ext_scaled, y_ext, lookback)
        mask = np.isfinite(y_ext_seq) & np.all(np.isfinite(X_ext_seq), axis=(1,2))
        X_ext_seq, y_ext_seq = X_ext_seq[mask], y_ext_seq[mask]
        ext_rmse, ext_r2 = evaluate_lstm_model(best_model, X_ext_seq, y_ext_seq, device)
        print(f"External LSTM RMSE: {ext_rmse:.4f}, R²: {ext_r2:.4f}")

    # --- Save all models ---
    for bucket in ttm_buckets:
        if bucket in models_xgb:
            models_xgb[bucket].save_model(f"xgb_model_{bucket}.json")
        if bucket in models_lgb:
            models_lgb[bucket].booster_.save_model(f"lgbm_model_{bucket}.txt")
    if best_model is not None:
        torch.save(best_model.state_dict(), "lstm_best_model.pth")

    # --- Feature Distributions (train vs external) ---
    feature_names = ['moneyness', 'T', 'historical_volatility']
    df_train_atm = train_df_atm.copy()
    df_ext_atm = test_external_df_atm.copy() if 'test_external_df_atm' in locals() else None
    for feat in feature_names:
        if feat in df_train_atm.columns and df_ext_atm is not None and feat in df_ext_atm.columns:
            plt.figure(figsize=(6,3))
            sns.histplot(df_train_atm[feat], color='blue', label='Train', stat='density', kde=True, alpha=0.5)
            sns.histplot(df_ext_atm[feat], color='red', label='External', stat='density', kde=True, alpha=0.5)
            plt.title(f"{feat} Distribution: Train vs External")
            plt.legend()
            plt.tight_layout()
            plt.savefig(f"feature_dist_{feat}.png")
            plt.close()

    # --- Sliding-Window RMSE/R² Plot ---
    if 'val_df' in locals():
        plt.figure(figsize=(8,4))
        plt.plot(val_df['window'], val_df['rmse_xgb'], marker='o', label='XGB RMSE')
        plt.plot(val_df['window'], val_df['rmse_lgb'], marker='o', label='LGBM RMSE')
        plt.xlabel('Validation Window')
        plt.ylabel('RMSE')
        plt.title('Sliding-Window RMSE (XGB vs LGBM)')
        plt.legend()
        plt.tight_layout()
        plt.savefig('sliding_window_rmse.png')
        plt.close()
        plt.figure(figsize=(8,4))
        plt.plot(val_df['window'], val_df['r2_xgb'], marker='o', label='XGB R²')
        plt.plot(val_df['window'], val_df['r2_lgb'], marker='o', label='LGBM R²')
        plt.xlabel('Validation Window')
        plt.ylabel('R²')
        plt.title('Sliding-Window R² (XGB vs LGBM)')
        plt.legend()
        plt.tight_layout()
        plt.savefig('sliding_window_r2.png')
        plt.close()

    # --- Predicted vs Actual Scatter (Test) ---
    def plot_pred_vs_actual(y_true, y_pred, model_name, split_name):
        plt.figure(figsize=(5,5))
        plt.scatter(y_true, y_pred, alpha=0.3)
        plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'k--', lw=2)
        plt.xlabel('Actual')
        plt.ylabel('Predicted')
        plt.title(f'{model_name} Predicted vs Actual ({split_name})')
        plt.tight_layout()
        plt.savefig(f'{model_name.lower()}_pred_vs_actual_{split_name.lower()}.png')
        plt.close()

    # Test set
    for bucket in ttm_buckets:
        test_mask = test_df_atm['ttm_bucket'] == bucket
        if test_mask.sum() > 0:
            # XGB
            if bucket in models_xgb:
                y_pred = models_xgb[bucket].predict(X_test[test_mask])
                plot_pred_vs_actual(y_test[test_mask], y_pred, f'XGB_{bucket}', 'Test')
            # LGBM
            if bucket in models_lgb:
                y_pred = models_lgb[bucket].predict(X_test[test_mask])
                plot_pred_vs_actual(y_test[test_mask], y_pred, f'LGBM_{bucket}', 'Test')
    # LSTM (test set, best config)
    if best_model is not None and best_config is not None:
        lookback, hidden_size, dropout, lr, batch_size = best_config
        X_test_seq, y_test_seq = create_lstm_sequences(X_test_lstm, y_test_lstm, lookback)
        valid_test = np.isfinite(y_test_seq) & np.all(np.isfinite(X_test_seq), axis=(1,2))
        X_test_seq, y_test_seq = X_test_seq[valid_test], y_test_seq[valid_test]
        lstm_preds, lstm_targets = [], []
        best_model.eval()
        with torch.no_grad():
            for i in range(0, len(X_test_seq), 128):
                X_batch = torch.FloatTensor(X_test_seq[i:i+128]).to(device)
                out = best_model(X_batch)
                lstm_preds.append(out.squeeze().cpu().numpy())
                lstm_targets.append(y_test_seq[i:i+128])
        lstm_preds = np.concatenate(lstm_preds)
        lstm_targets = np.concatenate(lstm_targets)
        plot_pred_vs_actual(lstm_targets, lstm_preds, 'LSTM', 'Test')

    # --- Feature Importance (XGB, LGBM) ---
    for bucket in ttm_buckets:
        if bucket in models_xgb:
            xgb.plot_importance(models_xgb[bucket], importance_type='gain', max_num_features=20, height=0.5)
            plt.title(f'XGB Feature Importance ({bucket})')
            plt.tight_layout()
            plt.savefig(f'xgb_feature_importance_{bucket}.png')
            plt.close()
        if bucket in models_lgb:
            importances = models_lgb[bucket].feature_importances_
            indices = np.argsort(importances)[::-1][:20]
            plt.figure(figsize=(8,5))
            plt.barh(np.array(feature_cols)[indices], importances[indices])
            plt.xlabel('Importance')
            plt.title(f'LGBM Feature Importance ({bucket})')
            plt.tight_layout()
            plt.savefig(f'lgbm_feature_importance_{bucket}.png')
            plt.close()

    # --- LSTM Training Curves ---
    # (If you want to track these, you need to store loss and val RMSE per epoch in train_one_lstm_trial)
    # For now, this is a placeholder for future extension.
    pass

    # --- Helper for MAPE ---
    def mape(y_true, y_pred):
        return np.mean(np.abs((y_true - y_pred) / np.clip(np.abs(y_true), 1e-8, None))) * 100

    # --- RMSE/R²/Config Comparison Table ---
    summary_rows = []
    # Test set
    for bucket in ttm_buckets:
        test_mask = test_df_atm['ttm_bucket'] == bucket
        if test_mask.sum() > 0:
            # XGB
            if bucket in models_xgb:
                X_test_df = pd.DataFrame(X_test, columns=feature_cols)
                y_pred = models_xgb[bucket].predict(X_test_df.iloc[test_mask.values])
                rmse = np.sqrt(mean_squared_error(y_test[test_mask], y_pred))
                r2 = r2_score(y_test[test_mask], y_pred)
                mape_val = mape(y_test[test_mask], y_pred)
                config = best_params_xgb.get(bucket, {})
                summary_rows.append({'Model': 'XGB', 'Split': 'Test', 'Bucket': bucket, 'RMSE': rmse, 'R2': r2, 'MAPE': mape_val, 'Config': str(config)})
            # LGBM
            if bucket in models_lgb:
                y_pred = models_lgb[bucket].predict(X_test[test_mask])
                rmse = np.sqrt(mean_squared_error(y_test[test_mask], y_pred))
                r2 = r2_score(y_test[test_mask], y_pred)
                mape_val = mape(y_test[test_mask], y_pred)
                config = best_params_lgb.get(bucket, {})
                summary_rows.append({'Model': 'LGBM', 'Split': 'Test', 'Bucket': bucket, 'RMSE': rmse, 'R2': r2, 'MAPE': mape_val, 'Config': str(config)})
    # LSTM (test set, best config)
    if best_model is not None and best_config is not None:
        lookback, hidden_size, dropout, lr, batch_size = best_config
        X_test_seq, y_test_seq = create_lstm_sequences(X_test_lstm, y_test_lstm, lookback)
        valid_test = np.isfinite(y_test_seq) & np.all(np.isfinite(X_test_seq), axis=(1,2))
        X_test_seq, y_test_seq = X_test_seq[valid_test], y_test_seq[valid_test]
        lstm_preds, lstm_targets = [], []
        best_model.eval()
        with torch.no_grad():
            for i in range(0, len(X_test_seq), 128):
                X_batch = torch.FloatTensor(X_test_seq[i:i+128]).to(device)
                out = best_model(X_batch)
                lstm_preds.append(out.squeeze().cpu().numpy())
                lstm_targets.append(y_test_seq[i:i+128])
        lstm_preds = np.concatenate(lstm_preds)
        lstm_targets = np.concatenate(lstm_targets)
        lstm_rmse = np.sqrt(mean_squared_error(lstm_targets, lstm_preds))
        lstm_r2 = r2_score(lstm_targets, lstm_preds)
        lstm_mape = mape(lstm_targets, lstm_preds)
        lstm_config = {'lookback': lookback, 'hidden_size': hidden_size, 'dropout': dropout, 'lr': lr, 'batch_size': batch_size}
        summary_rows.append({'Model': 'LSTM', 'Split': 'Test', 'Bucket': 'all', 'RMSE': lstm_rmse, 'R2': lstm_r2, 'MAPE': lstm_mape, 'Config': str(lstm_config)})
    # External set
    if best_model is not None and best_config is not None and 'test_external_df_atm' in locals():
        lookback, hidden_size, dropout, lr, batch_size = best_config
        X_ext_seq, y_ext_seq = create_lstm_sequences(X_ext_scaled, y_ext, lookback)
        mask = np.isfinite(y_ext_seq) & np.all(np.isfinite(X_ext_seq), axis=(1,2))
        X_ext_seq, y_ext_seq = X_ext_seq[mask], y_ext_seq[mask]
        lstm_preds, lstm_targets = [], []
        best_model.eval()
        with torch.no_grad():
            for i in range(0, len(X_ext_seq), 128):
                X_batch = torch.FloatTensor(X_ext_seq[i:i+128]).to(device)
                out = best_model(X_batch)
                lstm_preds.append(out.squeeze().cpu().numpy())
                lstm_targets.append(y_ext_seq[i:i+128])
        lstm_preds = np.concatenate(lstm_preds)
        lstm_targets = np.concatenate(lstm_targets)
        lstm_rmse = np.sqrt(mean_squared_error(lstm_targets, lstm_preds))
        lstm_r2 = r2_score(lstm_targets, lstm_preds)
        lstm_mape = mape(lstm_targets, lstm_preds)
        lstm_config = {'lookback': lookback, 'hidden_size': hidden_size, 'dropout': dropout, 'lr': lr, 'batch_size': batch_size}
        summary_rows.append({'Model': 'LSTM', 'Split': 'External', 'Bucket': 'all', 'RMSE': lstm_rmse, 'R2': lstm_r2, 'MAPE': lstm_mape, 'Config': str(lstm_config)})
    if 'test_external_df_atm' in locals():
        for bucket in ttm_buckets:
            ext_mask = test_external_df_atm['ttm_bucket'] == bucket
            if ext_mask.sum() > 0:
                # XGB
                if bucket in models_xgb:
                    X_ext_df = pd.DataFrame(X_test_external, columns=feature_cols)
                    y_pred = models_xgb[bucket].predict(X_ext_df.iloc[ext_mask.values])
                    rmse = np.sqrt(mean_squared_error(y_test_external[ext_mask], y_pred))
                    r2 = r2_score(y_test_external[ext_mask], y_pred)
                    mape_val = mape(y_test_external[ext_mask], y_pred)
                    config = best_params_xgb.get(bucket, {})
                    summary_rows.append({'Model': 'XGB', 'Split': 'External', 'Bucket': bucket, 'RMSE': rmse, 'R2': r2, 'MAPE': mape_val, 'Config': str(config)})
                # LGBM
                if bucket in models_lgb:
                    y_pred = models_lgb[bucket].predict(X_test_external[ext_mask])
                    rmse = np.sqrt(mean_squared_error(y_test_external[ext_mask], y_pred))
                    r2 = r2_score(y_test_external[ext_mask], y_pred)
                    mape_val = mape(y_test_external[ext_mask], y_pred)
                    config = best_params_lgb.get(bucket, {})
                    summary_rows.append({'Model': 'LGBM', 'Split': 'External', 'Bucket': bucket, 'RMSE': rmse, 'R2': r2, 'MAPE': mape_val, 'Config': str(config)})
    summary_df = pd.DataFrame(summary_rows)
    print("\n--- RMSE/R²/Config Comparison Table ---")
    print(summary_df)
    summary_df.to_csv('model_rmse_r2_config_comparison.csv', index=False)

    # --- Metrics Table (RMSE, R2, MAPE) ---
    metrics_cols = ['Model','Split','Bucket','RMSE','R2','MAPE']
    metrics_df = summary_df[metrics_cols]
    metrics_df.to_csv('model_metrics_comparison.csv', index=False)
    # --- Hyperparameter Table (Config) ---
    config_cols = ['Model','Split','Bucket','Config']
    config_df = summary_df[config_cols]
    config_df.to_csv('model_hyperparams_comparison.csv', index=False)

    # --- Save tables as images ---
    def save_table_image(df, filename, title=None):
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(min(20, 2+2*len(df.columns)), 1+0.5*len(df)))
        ax.axis('off')
        tbl = ax.table(cellText=df.values, colLabels=df.columns, loc='center', cellLoc='center')
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(10)
        tbl.scale(1.2, 1.2)
        if title:
            plt.title(title)
        plt.tight_layout()
        plt.savefig(filename)
        plt.close()

    # XGB/LGBM metrics table
    xgb_lgbm_metrics_df = metrics_df[metrics_df['Model'].isin(['XGB','LGBM'])].copy()
    if not xgb_lgbm_metrics_df.empty:
        save_table_image(xgb_lgbm_metrics_df, 'model_metrics_xgb_lgbm.png', title='XGB/LGBM Metrics Comparison')
    # LSTM metrics table
    lstm_metrics_df = metrics_df[metrics_df['Model']=='LSTM'].copy()
    if not lstm_metrics_df.empty:
        save_table_image(lstm_metrics_df, 'model_metrics_lstm.png', title='LSTM Metrics Comparison')
    # XGB/LGBM config table
    xgb_lgbm_config_df = config_df[config_df['Model'].isin(['XGB','LGBM'])].copy()
    if not xgb_lgbm_config_df.empty:
        save_table_image(xgb_lgbm_config_df, 'model_hyperparams_xgb_lgbm.png', title='XGB/LGBM Hyperparameters')
    # LSTM config table
    lstm_config_df = config_df[config_df['Model']=='LSTM'].copy()
    if not lstm_config_df.empty:
        save_table_image(lstm_config_df, 'model_hyperparams_lstm.png', title='LSTM Hyperparameters')

if __name__ == "__main__":
    main() 