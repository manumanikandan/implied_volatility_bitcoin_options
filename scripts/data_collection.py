"""
data_collection.py

GOAL:
Produce TWO separate final datasets (DataFrames), each merged with BTC spot:

1) Deribit Data (1h) + BTC Spot (1h)
   - Active + relevant expired options for the past year.

2) Tardis Monthly Data + BTC Spot (1h)
   - Once-a-month full-day data from Tardis for the past 12 months.

We end up with:
- deribit_final (the 1-hour Deribit data merged_asof with 1-hour spot)
- tardis_final (the monthly Tardis data merged_asof with 1-hour spot)

Small snippets (head) from both final datasets are printed for confirmation.
"""

import os
import time
import json
import logging
import datetime
import asyncio
import websockets
import gzip
import shutil
import pandas as pd
import numpy as np
import requests
import ccxt

# ========== CONFIG CONSTANTS ========== #
TARDIS_API_KEY = ""  # Provide your Tardis API key if applicable
DERIBIT_WS_URL = "wss://www.deribit.com/ws/api/v2"
DAYS_BACK_DERIBIT = 365  # 1 year back for Deribit

TARDIS_BASE_URL = "https://datasets.tardis.dev/v1"
TARDIS_EXCHANGE = "deribit"
TARDIS_DATA_TYPE = "trades"
TARDIS_SYMBOL = "OPTIONS"
MONTHS_BACK_TARDIS = 12  # Number of months of Tardis data

SPOT_SYMBOL = "BTC/USDT"
SPOT_TIMEFRAME = "1h"
DAYS_BACK_SPOT = 400  # 1 year back for spot data

# ========== LOGGING SETUP ========== #
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s:%(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

# ============================================================= #
#                   SHARED SPOT-ALIGN UTILS                     #
# ============================================================= #
def merge_asof_spot(options_df: pd.DataFrame, spot_df: pd.DataFrame, tolerance: str = "1h") -> pd.DataFrame:
    """
    Merge options data with the nearest spot price row based on 'timestamp'.
    Spot columns are renamed to avoid collision.
    """
    if options_df.empty or spot_df.empty:
        logger.warning("One of the DataFrames is empty, skipping merge_asof.")
        return options_df

    options_sorted = options_df.sort_values("timestamp").reset_index(drop=True)
    spot_sorted = spot_df.sort_values("timestamp").reset_index(drop=True)
    rename_map = {
        "open": "spot_open",
        "high": "spot_high",
        "low": "spot_low",
        "close": "spot_close",
        "volume": "spot_volume"
    }
    spot_sorted = spot_sorted.rename(columns=rename_map)
    merged = pd.merge_asof(
        left=options_sorted,
        right=spot_sorted,
        on="timestamp",
        direction="nearest",
        tolerance=pd.Timedelta(tolerance) if tolerance else None
    )
    return merged

# ============================================================= #
#                HELPER FOR PARSING TARDIS SYMBOL               #
# ============================================================= #
def parse_tardis_symbol(symbol: str):
    """
    Parse a Tardis option symbol expected to be in the format: "BTC-1MAR25-84000-P"
    Returns a tuple: (underlying, strike (as float), option_type, expiry_date (tz-aware))
    """
    try:
        parts = symbol.split("-")
        if len(parts) >= 4:
            underlying = parts[0]
            expiry_str = parts[1]  # e.g., "1MAR25"
            strike = float(parts[2])
            option_type = parts[3]
            # Parse expiry_str using strptime and assign UTC timezone.
            expiry_date = datetime.datetime.strptime(expiry_str, "%d%b%y").replace(tzinfo=datetime.timezone.utc)
            return underlying, strike, option_type, expiry_date
    except Exception as e:
        logger.error(f"Error parsing symbol {symbol}: {e}")
    return None, None, None, None

# ============================================================= #
#                   UPDATED DERIBIT DATA COLLECTION             #
# ============================================================= #
async def get_deribit_instruments():
    """
    Fetch both active and expired instruments from Deribit via WebSocket.
    """
    async with websockets.connect(DERIBIT_WS_URL) as websocket:
        active_msg = {
            "method": "public/get_instruments",
            "params": {
                "currency": "BTC",
                "kind": "option",
                "expired": "false",
                "include_old": "true"
            },
            "jsonrpc": "2.0",
            "id": 1
        }
        await websocket.send(json.dumps(active_msg))
        active_response = await websocket.recv()
        active_data = json.loads(active_response)
        
        expired_msg = {
            "method": "public/get_instruments",
            "params": {
                "currency": "BTC",
                "kind": "option",
                "expired": "true",
                "include_old": "true"
            },
            "jsonrpc": "2.0",
            "id": 2
        }
        await websocket.send(json.dumps(expired_msg))
        expired_response = await websocket.recv()
        expired_data = json.loads(expired_response)
        
        logger.info(f"Fetched {len(active_data.get('result', []))} active and {len(expired_data.get('result', []))} expired instruments.")
        return active_data.get('result', []), expired_data.get('result', [])

async def get_historical_data(websocket, instrument_id, start_ts, end_ts):
    """
    Fetch hourly OHLC data for an instrument in 30-day chunks to avoid rate limits.
    """
    all_data = {'ticks': [], 'open': [], 'high': [], 'low': [], 'close': [], 'volume': []}
    current_start = start_ts
    
    while current_start < end_ts:
        chunk_end = min(current_start + (30 * 24 * 60 * 60 * 1000), end_ts)
        msg = {
            "method": "public/get_tradingview_chart_data",
            "params": {
                "instrument_name": instrument_id,
                "start_timestamp": current_start,
                "end_timestamp": chunk_end,
                "resolution": "60"  # 1-hour intervals
            },
            "jsonrpc": "2.0",
            "id": 3
        }
        await websocket.send(json.dumps(msg))
        response = await websocket.recv()
        data = json.loads(response)
        chunk_data = data.get('result', {})
        
        if chunk_data and 'ticks' in chunk_data:
            for key in all_data.keys():
                all_data[key].extend(chunk_data.get(key, []))
            start_date = datetime.datetime.fromtimestamp(current_start/1000, tz=datetime.timezone.utc).strftime('%Y-%m-%d')
            end_date = datetime.datetime.fromtimestamp(chunk_end/1000, tz=datetime.timezone.utc).strftime('%Y-%m-%d')
            logger.info(f"{instrument_id}: Fetched data chunk from {start_date} to {end_date}")
        else:
            logger.warning(f"{instrument_id}: No data in chunk from {current_start} to {chunk_end}")
        current_start = chunk_end + 1
        await asyncio.sleep(0.5)
    
    return all_data

async def process_instruments(instruments, since, until, is_active: bool):
    """
    Process a list of instruments (active or expired) by fetching historical data and converting to DataFrames.
    """
    data_frames = []
    async with websockets.connect(DERIBIT_WS_URL) as websocket:
        for instrument in instruments:
            try:
                instrument_id = instrument['instrument_name']
                logger.info(f"Processing {'active' if is_active else 'expired'} instrument: {instrument_id}")
                hist_data = await get_historical_data(websocket, instrument_id, since, until)
                if not hist_data or not hist_data.get('ticks'):
                    logger.warning(f"Skipping {instrument_id} due to no data.")
                    continue

                df = pd.DataFrame({
                    "timestamp": hist_data["ticks"],
                    "open": hist_data["open"],
                    "high": hist_data["high"],
                    "low": hist_data["low"],
                    "close": hist_data["close"],
                    "volume": hist_data["volume"]
                })
                df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
                df["instrument_id"] = instrument_id
                df["strike_price"] = instrument.get("strike")
                # Keep expiry_date as tz-aware datetime
                df["expiry_date"] = pd.to_datetime(instrument.get("expiration_timestamp"), unit="ms", utc=True)
                df["option_type"] = instrument.get("option_type", "").lower()
                df["is_active"] = is_active
                df["days_till_expiry"] = (df["expiry_date"] - df["timestamp"]).dt.days
                data_frames.append(df)
                logger.info(f"Successfully processed {instrument_id} with {len(df)} records.")
            except Exception as e:
                logger.error(f"Error processing {instrument.get('instrument_name')}: {e}")
                continue
    return data_frames

def fetch_deribit_options():
    """
    Fetch Deribit options data (active and expired within the past year) and merge into a single DataFrame.
    Only BTC instruments are retained.
    """
    end_dt = datetime.datetime.now(datetime.timezone.utc)
    start_dt = end_dt - datetime.timedelta(days=DAYS_BACK_DERIBIT)
    since = int(start_dt.timestamp() * 1000)
    until = int(end_dt.timestamp() * 1000)
    logger.info(f"Fetching Deribit options data from {start_dt.date()} to {end_dt.date()}.")

    try:
        active_instr, expired_instr = asyncio.get_event_loop().run_until_complete(get_deribit_instruments())
        filtered_expired = [instr for instr in expired_instr if since <= instr.get("expiration_timestamp", 0) <= until]
        logger.info(f"Active instruments: {len(active_instr)}; Expired instruments in range: {len(filtered_expired)}")
        
        active_dfs = asyncio.get_event_loop().run_until_complete(process_instruments(active_instr, since, until, True))
        expired_dfs = asyncio.get_event_loop().run_until_complete(process_instruments(filtered_expired, since, until, False))
        
        if active_dfs or expired_dfs:
            combined_df = pd.concat(active_dfs + expired_dfs, ignore_index=True).sort_values("timestamp")
            # Ensure only BTC instruments are kept
            combined_df = combined_df[combined_df["instrument_id"].str.startswith("BTC")]
            combined_df["source"] = "deribit_1h"
            logger.info(f"Final Deribit DataFrame shape: {combined_df.shape}")
            return combined_df
        else:
            logger.warning("No Deribit data frames collected.")
            return pd.DataFrame()
    except Exception as e:
        logger.error(f"Error fetching Deribit options: {e}")
        return pd.DataFrame()

# ============================================================= #
#                   TARDIS MONTHLY FETCHING                     #
# ============================================================= #
def download_tardis_file(exchange, data_type, date_str, symbol):
    year, month, day = date_str.split("-")
    url = f"{TARDIS_BASE_URL}/{exchange}/{data_type}/{year}/{month}/{day}/{symbol}.csv.gz"
    headers = {"Authorization": f"Bearer {TARDIS_API_KEY}"} if TARDIS_API_KEY else {}
    local_dir = "./tardis_downloads"
    os.makedirs(local_dir, exist_ok=True)
    gz_path = os.path.join(local_dir, f"{exchange}_{data_type}_{date_str}_{symbol}.csv.gz")
    logger.info(f"Downloading {url} ...")
    try:
        response = requests.get(url, headers=headers, stream=True)
        response.raise_for_status()
        with open(gz_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        logger.info(f"Saved file to {gz_path}")
        return gz_path
    except Exception as e:
        logger.error(f"Error downloading {url}: {e}")
        return None

def extract_tardis_csv(gz_path):
    if not gz_path or not os.path.exists(gz_path):
        return pd.DataFrame()
    csv_path = gz_path.replace(".gz", "")
    try:
        with gzip.open(gz_path, "rb") as f_in, open(csv_path, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
        df = pd.read_csv(csv_path)
        return df
    except Exception as e:
        logger.error(f"Error extracting {gz_path}: {e}")
        return pd.DataFrame()

def fetch_tardis_monthly_data(months_back=MONTHS_BACK_TARDIS):
    now = datetime.datetime.utcnow()
    frames = []
    for i in range(months_back):
        date_month = now - datetime.timedelta(days=30 * i)
        date_str = date_month.strftime("%Y-%m-01")
        gz_path = download_tardis_file(TARDIS_EXCHANGE, TARDIS_DATA_TYPE, date_str, TARDIS_SYMBOL)
        if gz_path:
            df = extract_tardis_csv(gz_path)
            if not df.empty:
                df["source"] = "tardis_monthly"
                if "timestamp" in df.columns:
                    if pd.api.types.is_integer_dtype(df["timestamp"]):
                        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="us", utc=True, errors="coerce")
                        df.dropna(subset=["timestamp"], inplace=True)
                frames.append(df)
    if not frames:
        logger.warning("No Tardis data frames collected.")
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True).sort_values("timestamp")
    logger.info(f"Tardis final data shape: {combined.shape}")
    return combined

# ============================================================= #
#                   SPOT PRICE FETCHING                         #
# ============================================================= #
def fetch_btc_spot_data(days_back=DAYS_BACK_SPOT, timeframe=SPOT_TIMEFRAME):
    binance = ccxt.binance()
    end_dt = datetime.datetime.utcnow()
    start_dt = end_dt - datetime.timedelta(days=days_back)
    since = int(start_dt.timestamp() * 1000)
    all_ohlcv = []
    limit = 500
    while True:
        try:
            ohlcv = binance.fetch_ohlcv(SPOT_SYMBOL, timeframe=timeframe, since=since, limit=limit)
        except Exception as e:
            logger.error(f"Error fetching spot data: {e}")
            break
        if not ohlcv:
            break
        all_ohlcv.extend(ohlcv)
        since = ohlcv[-1][0] + 1
        if ohlcv[-1][0] >= int(end_dt.timestamp() * 1000):
            break
        time.sleep(1)
    if not all_ohlcv:
        logger.warning("No spot data collected.")
        return pd.DataFrame()
    df = pd.DataFrame(all_ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["source"] = f"binance_spot_{timeframe}"
    logger.info(f"Spot data shape: {df.shape}")
    return df

# ============================================================= #
#                ADD NEW COLUMNS TO TARDIS DATA                 #
# ============================================================= #
def enrich_tardis_data(tardis_df: pd.DataFrame) -> pd.DataFrame:
    """
    Parse the 'symbol' column (if it exists) in the Tardis dataset to extract:
    - underlying, strike_price, option_type, and expiry_date.
    Then compute days_till_expiry.
    """
    # Check if the symbol column exists
    if "symbol" in tardis_df.columns:
        # Apply the parsing function to each row
        parsed = tardis_df["symbol"].apply(parse_tardis_symbol)
        # Create new columns if parsing succeeded
        tardis_df["underlying"] = parsed.apply(lambda x: x[0] if x[0] is not None else None)
        tardis_df["strike_price"] = parsed.apply(lambda x: x[1] if x[1] is not None else None)
        tardis_df["option_type"] = parsed.apply(lambda x: x[2] if x[2] is not None else None)
        tardis_df["expiry_date"] = parsed.apply(lambda x: x[3] if x[3] is not None else pd.NaT)
        # Compute days_till_expiry based on the difference between expiry_date and the option timestamp
        tardis_df["timestamp"] = pd.to_datetime(tardis_df["timestamp"], utc=True)
        tardis_df["days_till_expiry"] = (tardis_df["expiry_date"] - tardis_df["timestamp"]).dt.days
    return tardis_df

# ============================================================= #
#                   ENHANCED TARDIS DATASET                     #
# ============================================================= #
def get_tardis_dataset() -> pd.DataFrame:
    logger.info("Collecting Tardis monthly dataset + 1h spot.")
    tardis_df = fetch_tardis_monthly_data(MONTHS_BACK_TARDIS)
    # Filter to include only BTC options if the symbol column exists
    if "symbol" in tardis_df.columns:
        tardis_df = tardis_df[tardis_df["symbol"].str.startswith("BTC")]
    tardis_df = enrich_tardis_data(tardis_df)
    
    # Fetch BTC spot data and ensure timestamps are UTC
    spot_df = fetch_btc_spot_data(days_back=DAYS_BACK_SPOT, timeframe="1h")
    spot_df["timestamp"] = pd.to_datetime(spot_df["timestamp"], utc=True)
    tardis_df["timestamp"] = pd.to_datetime(tardis_df["timestamp"], utc=True)
    
    # Log the date ranges to verify overlap
    logger.info("Spot data date range: {} to {}".format(spot_df["timestamp"].min(), spot_df["timestamp"].max()))
    logger.info("Tardis data date range: {} to {}".format(tardis_df["timestamp"].min(), tardis_df["timestamp"].max()))
    
    # Up-sample the spot data to 1-second frequency and interpolate
    spot_series = spot_df.set_index("timestamp")["close"]
    full_index = pd.date_range(start=spot_series.index.min(), end=spot_series.index.max(), freq='S', tz=spot_series.index.tz)
    spot_full = spot_series.reindex(full_index).interpolate(method="time").ffill()
    
    # Reindex to Tardis timestamps using nearest match (now that the spot series is at 1-second resolution)
    interpolated_spot = spot_full.reindex(tardis_df["timestamp"], method="nearest")
    tardis_df["spot_close"] = interpolated_spot.values

    logger.info(f"Tardis dataset with interpolated spot price shape: {tardis_df.shape}")
    print(tardis_df.head(10))
    return tardis_df





# ============================================================= #
#                   ASSEMBLING FINAL DATASETS                   #
# ============================================================= #
def get_deribit_dataset() -> pd.DataFrame:
    logger.info("Collecting Deribit dataset + 1h spot.")
    start_time = time.perf_counter()
    deribit_df = fetch_deribit_options()
    deribit_elapsed = time.perf_counter() - start_time
    logger.info(f"Deribit data fetched in {deribit_elapsed:.2f} seconds.")
    spot_df = fetch_btc_spot_data(days_back=DAYS_BACK_DERIBIT, timeframe="1h")
    deribit_final = merge_asof_spot(deribit_df, spot_df, tolerance="1h")
    logger.info(f"Deribit merged final shape: {deribit_final.shape}")
    print(deribit_final.head(10))
    return deribit_final

def main():
    logger.info("=== Generating Deribit Final Dataset ===")
    deribit_final = get_deribit_dataset()
    deribit_final.to_csv("derebit_final_full.csv", index=False)
    logger.info("=== Generating Tardis Final Dataset ===")
    tardis_final = get_tardis_dataset()
    tardis_final.to_csv("tardis_final_full.csv", index=False)
    
    # Save the BTC spot data to CSV for verification
    spot_df = fetch_btc_spot_data(days_back=DAYS_BACK_SPOT, timeframe=SPOT_TIMEFRAME)
    spot_df.to_csv("BTC_spot_prices.csv", index=False)
    logger.info("BTC spot prices saved to BTC_spot_prices.csv")
    
    logger.info("Data collection complete!")
    logger.info(f"Deribit Final shape: {deribit_final.shape}")
    logger.info(f"Tardis Final shape: {tardis_final.shape}")

if __name__ == "__main__":
    main()


