import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from scipy.stats import norm

def calculate_historical_volatility(df, window=30):
    """Calculate historical volatility using a rolling window."""
    # Calculate daily returns
    df['daily_returns'] = df['spot_close'].pct_change()
    
    # Calculate rolling standard deviation of returns
    # Annualize by multiplying by sqrt(252) (trading days in a year)
    df['historical_volatility'] = df['daily_returns'].rolling(window=window).std() * np.sqrt(252)
    return df

def calculate_option_greeks(df):
    """Calculate basic option Greeks without interest rate dependency."""
    # Convert time to years if not already
    if 'T' not in df.columns:
        df['T'] = (df['expiry_date'] - df['timestamp']).dt.days / 365.0
    
    # Calculate d1 and d2 for Black-Scholes
    df['d1'] = (np.log(df['spot_close'] / df['strike_price']) + 
                (0.5 * df['implied_volatility']**2) * df['T']) / (df['implied_volatility'] * np.sqrt(df['T']))
    df['d2'] = df['d1'] - df['implied_volatility'] * np.sqrt(df['T'])
    
    # Calculate Delta (sensitivity to price changes)
    df['delta'] = norm.cdf(df['d1'])
    
    # Calculate Gamma (sensitivity of delta to price changes)
    df['gamma'] = norm.pdf(df['d1']) / (df['spot_close'] * df['implied_volatility'] * np.sqrt(df['T']))
    
    # Calculate Theta (time decay) without interest rate
    df['theta'] = -df['spot_close'] * norm.pdf(df['d1']) * df['implied_volatility'] / (2 * np.sqrt(df['T']))
    
    # Calculate Vega (sensitivity to volatility changes)
    df['vega'] = df['spot_close'] * np.sqrt(df['T']) * norm.pdf(df['d1'])
    
    # Note: We're not calculating Rho anymore since it's interest rate dependent
    
    return df

# --- Configuration ---
INPUT_CSV = "derebit_final_usd_iv.csv"  # Adjust as needed
TRAIN_OUTPUT_CSV = "processed_train.csv"
TEST_OUTPUT_CSV = "processed_test.csv"

# --- Preprocessing Steps ---

# 1. Load the dataset
df = pd.read_csv(INPUT_CSV)
original_shape = df.shape
print(f"Original dataset shape: {original_shape}")
print("Columns in input CSV:", df.columns.tolist())

# 2. Convert 'timestamp' and 'expiry_date' to timezone-aware datetime objects.
# We let Pandas infer the format.
df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, infer_datetime_format=True, errors='coerce')
df["expiry_date"] = pd.to_datetime(df["expiry_date"], utc=True, infer_datetime_format=True, errors='coerce')
print(f"Shape after datetime conversion: {df.shape}")

# 3. Create a new 'moneyness' column using the raw values.
# (moneyness = strike_price / spot_close)
if "strike_price" in df.columns and "spot_close" in df.columns:
    df["moneyness"] = df["strike_price"] / df["spot_close"]
print(f"Shape after moneyness calculation: {df.shape}")

# 4. Calculate historical volatility
df = calculate_historical_volatility(df)
print("\nHistorical volatility statistics:")
print(df['historical_volatility'].describe())

# 5. Calculate option Greeks
df = calculate_option_greeks(df)
print("\nOption Greeks statistics:")
greeks_cols = ['delta', 'gamma', 'theta', 'vega']
print(df[greeks_cols].describe())

# 6. Encode option type if not already numeric.
if "option_type" in df.columns and not pd.api.types.is_numeric_dtype(df["option_type"]):
    df["option_type_encoded"] = df["option_type"].apply(lambda x: 1 if str(x).strip().lower() in ["c", "call"] else 0)
print(f"Shape after option type encoding: {df.shape}")

# 7. Drop rows with missing values in key columns.
# We assume these key columns are: timestamp, expiry_date, option_price_usd, T, strike_price, spot_close, and moneyness.
key_cols = ["timestamp", "expiry_date", "option_price_usd", "T", "strike_price", "spot_close", "moneyness", 
            "implied_volatility", "historical_volatility"] + greeks_cols
df = df.dropna(subset=key_cols)
print(f"Shape after dropping missing values: {df.shape}")

# 8. Remove outliers using IQR method for moneyness
Q1 = df["moneyness"].quantile(0.25)
Q3 = df["moneyness"].quantile(0.75)
IQR = Q3 - Q1
lower_bound = max(0, Q1 - 1.5 * IQR)  # Ensure lower bound is never negative
upper_bound = Q3 + 1.5 * IQR

print(f"\nMoneyness outlier detection:")
print(f"Q1: {Q1:.3f}")
print(f"Q3: {Q3:.3f}")
print(f"IQR: {IQR:.3f}")
print(f"Lower bound: {lower_bound:.3f}")
print(f"Upper bound: {upper_bound:.3f}")

# Remove outliers
df = df[(df["moneyness"] >= lower_bound) & (df["moneyness"] <= upper_bound)]
print(f"Shape after removing moneyness outliers: {df.shape}")
print(f"Number of outliers removed: {original_shape[0] - df.shape[0]}")

# 9. Sort the data chronologically (important for time series).
df = df.sort_values("timestamp")
print(f"Shape after sorting: {df.shape}")

# 10. Split data into training and testing sets based on time (chronological split).
split_index = int(0.7 * len(df))
train_df = df.iloc[:split_index].copy()
test_df = df.iloc[split_index:].copy()

# 11. Scale numerical features (but leave 'moneyness' unscaled).
# We'll scale option_price_usd, spot_close, strike_price, and T.
scaler = StandardScaler()
features_to_scale = ["option_price_usd", "spot_close", "strike_price", "T", 
                     "historical_volatility", "delta", "gamma", "theta", "vega"]

for col in features_to_scale:
    train_df[col + "_scaled"] = scaler.fit_transform(train_df[[col]])
    test_df[col + "_scaled"] = scaler.transform(test_df[[col]])

# 12. Save the processed datasets to CSV files.
train_df.to_csv(TRAIN_OUTPUT_CSV, index=False)
test_df.to_csv(TEST_OUTPUT_CSV, index=False)

print("\nData preprocessing summary:")
print(f"Original dataset shape: {original_shape}")
print(f"Final train set shape: {train_df.shape}")
print(f"Final test set shape: {test_df.shape}")
print(f"Total rows removed: {original_shape[0] - (train_df.shape[0] + test_df.shape[0])}")
