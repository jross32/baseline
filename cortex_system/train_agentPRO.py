#
# Geminmoney Codine - Cortex System
# Module 4: The AI Agent Trainer
#
import pandas as pd
from stable_baselines3 import PPO
from trading_env import TradingEnv
import os

# --- Configuration ---
# How many steps the agent will train for. 100,000 is a good start.
# For a production model, this would be in the millions.
TRAINING_TIMESTEPS = 10000000
MODEL_SAVE_PATH = "models/ppo_traderPRO"

# --- Main Execution ---
if __name__ == '__main__':
    print("Loading feature-rich data...")
    # Make sure this filename is correct
    df = pd.read_parquet("data/BTCUSD_1h_features.parquet")

    print("Creating the trading environment...")
    env = TradingEnv(df)

    print("Instantiating the PPO Agent...")
    # We are using the PPO algorithm.
    # "MlpPolicy" means it will use a standard neural network (Multi-Layer Perceptron).
    # verbose=1 will print out the training progress.
    model = PPO("MlpPolicy", env, verbose=1)

    print(f"Starting the training process for {TRAINING_TIMESTEPS} timesteps...")
    # This is where the magic happens. The agent learns.
    # This will take some time. Be patient.
    model.learn(total_timesteps=TRAINING_TIMESTEPS)

    print("Training complete.")

    # --- Save the Trained Model ---
    # The trained agent's "brain" is now saved to a file.
    print(f"Saving the model to {MODEL_SAVE_PATH}.zip...")
    model.save(MODEL_SAVE_PATH)

    print("\n--- AI Model Training Complete ---")
    print(f"The model is saved and ready for evaluation at {MODEL_SAVE_PATH}.zip")
