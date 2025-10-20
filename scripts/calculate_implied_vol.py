#!/usr/bin/env python
import pandas as pd
import numpy as np
from py_vollib.black_scholes.implied_volatility import implied_volatility
import datetime
from fredapi import Fred
import sys

# --- Configuration ---
# Update these file paths as needed. For Deribit data, for example:
INPUT_CSV = r"C:\Users\manum\ML\ML Project\data\derebit_final_full.csv"       # or "tardis_final_full.csv"
OUTPUT_CSV = "derebit_final_usd_iv.csv"      # or "tardis_final_usd_iv.csv"
FRED_API_KEY = "beaa52154b0646f4ca8cd33f2389e916"  # Replace with your actual FRED API key

def get_risk_free_rate(date_str=None):
    """
    Fetch the 3-month T-bill yield from FRED (series 'DTB3') for a given date.
    Returns the rate as a decimal.
    """
    fred = Fred(api_key=FRED_API_KEY)
    if date_str is None:
        date_str = datetime.date.today().isoformat()
    rate_series = fred.get_series('DTB3', observation_start=date_str, observation_end=date_str)
    if not rate_series.empty:
        return rate_series.iloc[-1] / 100  # Convert percentage to decimal
    else:
        return 0.02

def black_scholes_call(S, K, T, r, sigma):
    from math import log, sqrt, exp
    from scipy.stats import norm
    d1 = (log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)
    return S * norm.cdf(d1) - K * exp(-r * T) * norm.cdf(d2)

def implied_volatility_func(market_price, S, K, T, r, flag):
    try:
        return implied_volatility(market_price, S, K, T, r, flag)
    except Exception as e:
        return np.nan

def compute_implied_volatility(row, r):
    """
    Compute implied volatility using py_vollib.
    Expects the following columns in row:
      - option_price_usd: Option price in USD.
      - spot_close: BTC spot price in USD.
      - strike_price: Strike price.
      - T: Time-to-expiry in years (computed as exact difference).
      - option_type: 'c' (or "call") or 'p' (or "put")
    """
    if row["T"] > 0 and pd.notnull(row["spot_close"]) and pd.notnull(row["strike_price"]) and pd.notnull(row["option_price_usd"]):
        try:
            flag = 'c' if row["option_type"].strip().lower() in ["c", "call"] else 'p'
            return implied_volatility_func(row["option_price_usd"], row["spot_close"], row["strike_price"], row["T"], r, flag)
        except Exception as e:
            return np.nan
    return np.nan

def main():
    # Load the input CSV file
    try:
        df = pd.read_csv(INPUT_CSV)
    except FileNotFoundError:
        print(f"Error: File '{INPUT_CSV}' not found.")
        sys.exit(1)
    
    print("Columns in input CSV:", df.columns.tolist())
    
    # Ensure the option price column exists.
    # Check for "option_price", "close", or "price".
    if "option_price" not in df.columns:
        if "close" in df.columns:
            df.rename(columns={"close": "option_price"}, inplace=True)
        elif "price" in df.columns:
            df.rename(columns={"price": "option_price"}, inplace=True)
        else:
            print("Error: Neither 'option_price', 'close', nor 'price' column found in the data.")
            sys.exit(1)
    
    # Ensure that the timestamp and expiry_date columns are parsed as timezone-aware datetime objects.
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, infer_datetime_format=True, errors='coerce')
    df["expiry_date"] = pd.to_datetime(df["expiry_date"], utc=True, infer_datetime_format=True, errors='coerce')

    
    # Compute time-to-expiry T as the difference (in seconds) divided by seconds in a year.
    df["T"] = (df["expiry_date"] - df["timestamp"]).dt.total_seconds() / (365 * 24 * 3600)
    
    # Convert option price from BTC to USD using the BTC spot price.
    df["option_price_usd"] = df["option_price"] * df["spot_close"]
    
    # Fetch risk-free rate from FRED
    r = get_risk_free_rate()
    print(f"Using risk-free rate: {r:.4f}")
    
    # Compute implied volatility for each row and store it in a new column.
    df["implied_volatility"] = df.apply(lambda row: compute_implied_volatility(row, r), axis=1)
    
    # Save the updated DataFrame to a new CSV file.
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Updated data with implied volatility saved to '{OUTPUT_CSV}'.")

if __name__ == "__main__":
    main()
