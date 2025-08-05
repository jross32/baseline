#
# Geminmoney Codine - Cortex System
# Module 1: Data Ingestion Engine
#
import os
import pandas as pd
from binance.client import Client
from dotenv import load_dotenv

# --- Configuration ---
# For security, we load API keys from a .env file.
# Create a file named .env in your project folder and add your keys like this:
# BINANCE_API_KEY=your_key_here
# BINANCE_API_SECRET=your_secret_here
load_dotenv()

API_KEY = os.getenv("BINANCE_API_KEY")
API_SECRET = os.getenv("BINANCE_API_SECRET")

# Make sure you have your API keys in the .env file
if not API_KEY or not API_SECRET:
    raise ValueError("API key and secret not found. Please set them in a .env file.")

# Initialize the client for Binance.US
client = Client(API_KEY, API_SECRET, tld='us')

def fetch_and_save_data(symbol, start_date, end_date, interval, file_path):
    """
    Fetches historical kline data from Binance.US and saves it to a Parquet file.

    Args:
        symbol (str): The trading pair symbol (e.g., 'BTCUSD').
        start_date (str): The start date for data fetching (e.g., "1 Jan, 2020").
        end_date (str): The end date for data fetching (e.g., "1 Jan, 2025").
        interval (str): The kline interval (e.g., Client.KLINE_INTERVAL_1HOUR).
        file_path (str): The path to save the output Parquet file.
    """
    print(f"Fetching historical data for {symbol} from {start_date} to {end_date}...")
    
    # Fetch the data from Binance
    klines = client.get_historical_klines(symbol, interval, start_date, end_date)
    
    print(f"Found {len(klines)} klines.")
    if not klines:
        print("No data found for the given parameters.")
        return

    # Define the structure of our DataFrame
    columns = [
        'timestamp', 'open', 'high', 'low', 'close', 'volume', 'close_time',
        'quote_asset_volume', 'number_of_trades', 'taker_buy_base_asset_volume',
        'taker_buy_quote_asset_volume', 'ignore'
    ]
    
    data = pd.DataFrame(klines, columns=columns)

    # --- Data Cleaning and Type Conversion ---
    # Convert timestamp to a readable datetime format and set it as the index
    data['timestamp'] = pd.to_datetime(data['timestamp'], unit='ms')
    data.set_index('timestamp', inplace=True)
    
    # Select and convert relevant columns to numeric types for calculations
    numeric_cols = ['open', 'high', 'low', 'close', 'volume', 'quote_asset_volume', 'number_of_trades']
    for col in numeric_cols:
        data[col] = pd.to_numeric(data[col], errors='coerce')

    # We only need the core data for now
    data = data[['open', 'high', 'low', 'close', 'volume']]

    print("Data processing complete. Saving to file...")
    
    # Save to a Parquet file for efficiency
    try:
        data.to_parquet(file_path)
        print(f"Successfully saved data to {file_path}")
    except Exception as e:
        print(f"Error saving file: {e}")

# --- Main Execution ---
if __name__ == '__main__':
    # Define the parameters for the data we want to download
    TARGET_SYMBOL = 'BTCUSD'
    START = "1 Jan, 2020"
    # We use today's date so the data is always fresh when we run it.
    END = pd.to_datetime('today').strftime("%d %b, %Y") 
    TIME_INTERVAL = Client.KLINE_INTERVAL_1HOUR
    
    # Create a 'data' directory if it doesn't exist
    if not os.path.exists('data'):
        os.makedirs('data')
        
    OUTPUT_FILE = f"data/{TARGET_SYMBOL}_{TIME_INTERVAL}.parquet"

    # Run the function
    fetch_and_save_data(
        symbol=TARGET_SYMBOL,
        start_date=START,
        end_date=END,
        interval=TIME_INTERVAL,
        file_path=OUTPUT_FILE
    )