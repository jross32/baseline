#
# Geminmoney Codine - Cortex System
# Module 2: Feature Engineering Engine (Final Corrected Version)
#
import pandas as pd
import pandas_ta as ta
import os

def generate_features(data):
    """
    Generates technical analysis features for the given financial data.

    Args:
        data (pd.DataFrame): DataFrame with 'open', 'high', 'low', 'close', 'volume'.

    Returns:
        pd.DataFrame: DataFrame with added feature columns.
    """
    print("Generating features...")

    custom_strategy = ta.Strategy(
        name="CortexSignals",
        description="RSI, MACD, Bollinger Bands, EMAs for the Cortex AI",
        ta=[
            {"kind": "ema", "length": 21},
            {"kind": "ema", "length": 50},
            {"kind": "ema", "length": 100},
            {"kind": "rsi", "length": 14},
            {"kind": "bbands", "length": 20},
            {"kind": "macd", "fast": 12, "slow": 26, "signal": 9}
        ]
    )

    data.ta.strategy(custom_strategy)

    print("Features generated. Cleaning data...")

    data.dropna(inplace=True)

    print("Data cleaning complete.")
    return data


# --- Main Execution ---
if __name__ == '__main__':
    # --- ADDED VARIABLE DEFINITIONS ---
    # We must define the variables used to build our file paths.
    TARGET_SYMBOL = 'BTCUSD'
    TIME_INTERVAL = '1h'

    # This path must match the output file from our data_collector.py script
    RAW_DATA_FILE = f"data/{TARGET_SYMBOL}_{TIME_INTERVAL}.parquet"

    # This is the new file we will create
    FEATURES_DATA_FILE = f"data/{TARGET_SYMBOL}_{TIME_INTERVAL}_features.parquet"

    # --- Verification Step ---
    if not os.path.exists(RAW_DATA_FILE):
        raise FileNotFoundError(f"Raw data file not found at {RAW_DATA_FILE}. Please run data_collector.py first.")

    print(f"Loading raw data from {RAW_DATA_FILE}...")
    raw_df = pd.read_parquet(RAW_DATA_FILE)

    # --- Generate and Save Features ---
    df_features = generate_features(raw_df)

    print(f"Saving enriched data with features to {FEATURES_DATA_FILE}...")
    df_features.to_parquet(FEATURES_DATA_FILE)

    # --- Final Verification ---
    print("\n--- Feature-Enriched Data Sample (last 5 rows) ---")
    print(df_features.tail())
    print(f"\nSuccessfully created file with {len(df_features.columns)} columns.")
