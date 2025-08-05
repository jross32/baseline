#
# Geminmoney Codine - Cortex System
# Module 3: The Reinforcement Learning Environment (V8 - The Final Synthesis)
#
import gymnasium as gym
import numpy as np
import pandas as pd
from collections import deque

class TradingEnv(gym.Env):
    """
    V8: A synthesis of all learnings. Rewards a combination of Sharpe Ratio
    and absolute PnL to create a professional, profit-seeking agent.
    """
    metadata = {'render_modes': ['human']}

    def __init__(self, df, initial_balance=10000, trade_fee_percent=0.1, lookback_window=100):
        super(TradingEnv, self).__init__()

        self.df = df
        self.initial_balance = initial_balance
        self.trade_fee_multiplier = 1 - (trade_fee_percent / 100)
        self.lookback_window = lookback_window

        self.action_space = gym.spaces.Discrete(3)

        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(len(df.columns) + 3,),
            dtype=np.float64
        )

        self.returns_history = deque(maxlen=self.lookback_window)

    def _get_obs(self):
        market_obs = self.df.iloc[self.current_step].values
        norm_balance = self.balance / self.initial_balance
        norm_shares_held = self.shares_held / self.initial_balance
        norm_net_worth = self.net_worth / self.initial_balance
        portfolio_obs = np.array([norm_balance, norm_shares_held, norm_net_worth])
        return np.concatenate((market_obs, portfolio_obs))

    def _get_info(self):
        return { "net_worth": self.net_worth, "sharpe_ratio": self._calculate_sharpe() }

    def _calculate_sharpe(self):
        if len(self.returns_history) < 2: return 0
        returns = np.array(self.returns_history)
        # Use a small epsilon to prevent division by zero
        std_dev = np.std(returns) + 1e-9
        sharpe = np.mean(returns) / std_dev
        # We can scale the sharpe to be more impactful
        return sharpe * 100

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.balance = self.initial_balance
        self.shares_held = 0
        self.net_worth = self.initial_balance
        self.returns_history.clear()

        self.current_step = np.random.randint(self.lookback_window, len(self.df) - 100)

        return self._get_obs(), self._get_info()

    def step(self, action):
        current_price = self.df['close'].iloc[self.current_step]
        prev_net_worth = self.net_worth

        if action == 2 and self.balance > 0:
            shares_to_buy = self.balance / current_price
            self.shares_held += shares_to_buy * self.trade_fee_multiplier
            self.balance = 0
        elif action == 0 and self.shares_held > 0:
            self.balance += self.shares_held * current_price * self.trade_fee_multiplier
            self.shares_held = 0

        self.net_worth = self.balance + (self.shares_held * current_price)

        # --- V8 HYBRID REWARD ---
        # 1. The risk-adjusted return (Sharpe Ratio)
        step_return = (self.net_worth - prev_net_worth) / prev_net_worth if prev_net_worth != 0 else 0
        self.returns_history.append(step_return)
        sharpe_reward = self._calculate_sharpe()

        # 2. The absolute profit-seeking incentive
        pnl_reward = (self.net_worth - self.initial_balance) / self.initial_balance

        # Combine them. The agent must now find a strategy that is both
        # profitable AND has a good risk/reward profile.
        reward = sharpe_reward + pnl_reward
        # --- End of V8 Reward ---

        self.current_step += 1
        terminated = self.net_worth <= self.initial_balance * 0.5 or self.current_step >= len(self.df) - 1
        truncated = False
        obs = self._get_obs()
        info = self._get_info()

        return obs, reward, terminated, truncated, info
