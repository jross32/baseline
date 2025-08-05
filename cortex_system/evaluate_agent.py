#
# Geminmoney Codine - Cortex System
# Module 5: The AI Agent Evaluator (with Stop-Loss Risk Manager)
#
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import A2C
from trading_env import TradingEnv
import argparse
from pandas.tseries.offsets import DateOffset

# --- Configuration ---
MODEL_PATH = "models/a2c_trader.zip"
DATA_FILE = "data/BTCUSD_1h_features.parquet"
STOP_LOSS_PCT = 0.10 # 10% stop-loss

# --- Main Execution ---
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluate a trained AI trading agent.")
    parser.add_argument('--period', type=str, default='all', help="Backtest period, e.g., '30d', '6m', '1y'.")
    args = parser.parse_args()

    print("Loading data and creating base environment...")
    full_df = pd.read_parquet(DATA_FILE)

    # Data Slicing Logic
    if args.period.lower() != 'all':
        try:
            value = int(args.period[:-1]); unit = args.period[-1].lower()
            end_date = full_df.index[-1]
            if unit == 'd': start_date = end_date - DateOffset(days=value)
            elif unit == 'm': start_date = end_date - DateOffset(months=value)
            elif unit == 'y': start_date = end_date - DateOffset(years=value)
            else: raise ValueError("Invalid time unit.")
            df = full_df.loc[start_date:]; print(f"Backtesting on custom period: Last {value}{unit}")
        except Exception as e:
            print(f"Error parsing period '{args.period}'. Defaulting to 'all'. Error: {e}"); df = full_df
    else:
        df = full_df; print("Backtesting on all available data.")

    env = TradingEnv(df)

    print(f"Loading the trained model from {MODEL_PATH}...")
    model = A2C.load(MODEL_PATH, env=env)

    print("Starting backtest with Stop-Loss Risk Manager...")
    obs, info = env.reset()

    net_worth_history = [env.initial_balance]
    total_trades = 0; done = False
    start_index = env.current_step

    # --- Risk Manager State ---
    position_open = False
    stop_loss_price = 0

    while not done:
        # --- RISK MANAGER: STOP-LOSS CHECK (runs before the AI thinks) ---
        if position_open:
            current_low_price = df['low'].iloc[env.current_step]
            if current_low_price <= stop_loss_price:
                # STOP-LOSS TRIGGERED: Force a SELL action
                action = 0 # Force sell
                total_trades += 1
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                net_worth_history.append(info['net_worth'])
                position_open = False # Position is now closed
                print(f"[{df.index[env.current_step]}] STOP-LOSS TRIGGERED at ${current_low_price:.2f}. Overriding AI.")
                continue # Skip to the next day, AI doesn't get to act.
        # --- End of Risk Manager Check ---

        # AI makes its decision
        action, _states = model.predict(obs, deterministic=True)

        # --- Simulate Trade & Update Risk Manager State ---
        if action == 2 and not position_open: # AI wants to BUY
            total_trades += 1
            entry_price = df['close'].iloc[env.current_step]
            stop_loss_price = entry_price * (1 - STOP_LOSS_PCT)
            position_open = True
            print(f"[{df.index[env.current_step]}] AI decided to BUY at ${entry_price:.2f}. Stop-loss set to ${stop_loss_price:.2f}")

        elif action == 0 and position_open: # AI wants to SELL
            total_trades += 1
            position_open = False # Position is now closed
            print(f"[{df.index[env.current_step]}] AI decided to SELL.")

        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        net_worth_history.append(info['net_worth'])

    print("Backtest complete.")

    # --- Reporting (code is unchanged) ---
    initial_balance = env.initial_balance; final_net_worth = net_worth_history[-1]
    total_profit_loss = final_net_worth - initial_balance
    total_profit_loss_pct = (total_profit_loss / initial_balance) * 100
    report_df = df.iloc[start_index : start_index + len(net_worth_history)]
    benchmark_final_worth = initial_balance / report_df['close'].iloc[0] * report_df['close'].iloc[-1]
    benchmark_profit_loss = benchmark_final_worth - initial_balance
    benchmark_profit_loss_pct = (benchmark_profit_loss / initial_balance) * 100
    net_worth_series = pd.Series(net_worth_history); running_max = net_worth_series.cummax()
    drawdown = (net_worth_series - running_max) / running_max
    max_drawdown_pct = drawdown.min() * 100
    print("\n" + "="*50); print(" CORTEX AI AGENT: PERFORMANCE REPORT (A2C Model w/ Stop-Loss)"); print("="*50)
    print(f" Period: {report_df.index[0].strftime('%Y-%m-%d')} to {report_df.index[-1].strftime('%Y-%m-%d')}")
    print("\n--- Agent Performance ---"); print(f" Final Net Worth: ${final_net_worth:,.2f}"); print(f" Profit/Loss:     ${total_profit_loss:,.2f} ({total_profit_loss_pct:.2f}%)")
    print(f" Total Trades (Executed): {total_trades}"); print(f" Max Drawdown:    {max_drawdown_pct:.2f}%")
    print("\n--- Benchmark (Buy & Hold) ---"); print(f" Final Net Worth: ${benchmark_final_worth:,.2f}"); print(f" Profit/Loss:     ${benchmark_profit_loss:,.2f} ({benchmark_profit_loss_pct:.2f}%)")
    print("\n" + "="*50)
    print("\nGenerating performance plot...")
    plot_df = pd.DataFrame({'Net Worth': net_worth_history}, index=report_df.index)
    plt.figure(figsize=(15, 6)); plt.plot(plot_df.index, plot_df['Net Worth'], label='AI Agent (A2C w/ Stop-Loss)')
    benchmark_plot_series = initial_balance / report_df['close'].iloc[0] * report_df['close']
    plt.plot(report_df.index, benchmark_plot_series, label='Buy and Hold Benchmark', linestyle='--')
    plt.title(f"AI Agent Backtest Performance (with Stop-Loss)"); plt.xlabel("Date"); plt.ylabel("Net Worth (USD)")
    plt.legend(); plt.grid(True); plt.show()
