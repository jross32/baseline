#
# Geminmoney Codine - Cortex System
# Module 4: The AI Agent Trainer (Using A2C Algorithm)
#
import pandas as pd
from stable_baselines3 import A2C
from trading_env import TradingEnv
import os

# --- Configuration ---
TRAINING_TIMESTEPS = 100000
# We'll save this model as a2c_trader_v6 conceptually.
# The filename reflects the algorithm being used.
MODEL_SAVE_PATH = "models/a2c_trader"

# --- Main Execution ---
if __name__ == '__main__':
    print("Loading feature-rich data for V6 training...")
    df = pd.read_parquet("data/BTCUSD_1h_features.parquet")

    print("Creating the V6 trading environment...")
    env = TradingEnv(df)

    print("Instantiating the A2C Agent...")
    # We are using the A2C algorithm.
    model = A2C("MlpPolicy", env, verbose=1)

    print(f"Starting the training process for {TRAINING_TIMESTEPS} timesteps...")
    model.learn(total_timesteps=TRAINING_TIMESTEPS)

    print("Training complete.")

    print(f"Saving the model to {MODEL_SAVE_PATH}.zip...")
    model.save(MODEL_SAVE_PATH)

    print("\n--- AI Model Training Complete ---")
    print(f"The model is saved and ready for evaluation at {MODEL_SAVE_PATH}.zip")
