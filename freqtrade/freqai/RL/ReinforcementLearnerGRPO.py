"""FreqAI ReinforcementLearner for Optimus GRPO.

On-policy RL with group-relative advantages, action masking, and adaptive entropy.
Bypasses SB3 — uses optimus.rl.model.GRPOModel directly.

Usage:
    "freqaimodel": "ReinforcementLearnerGRPO"
    "rl_config": {
        "model_type": "GRPO",
        "max_iterations": 100,
        "group_size": 4,
        "learning_rate": 1e-4,
        "n_epochs": 4,
        "entropy_coef": 0.02,
        "gamma": 0.99,
        "net_arch": [64, 64],
        "n_workers": 0,
        "drop_ohlc_from_features": true,
        "model_reward_parameters": {"rr": 1.0, "profit_aim": 0.025}
    }
"""

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from pandas import DataFrame

from freqtrade.freqai.data_kitchen import FreqaiDataKitchen
from freqtrade.freqai.RL.Base5ActionRLEnv import Actions, Base5ActionRLEnv
from freqtrade.freqai.RL.BaseEnvironment import Positions
from freqtrade.freqai.RL.BaseReinforcementLearningModel import BaseReinforcementLearningModel

from optimus.rl.model import GRPOConfig, GRPOModel

logger = logging.getLogger(__name__)


class ReinforcementLearnerGRPO(BaseReinforcementLearningModel):
    """
    GRPO (Group Relative Policy Optimization) learner for FreqAI.

    Custom model type — no SB3 dependency. Uses optimus.rl.model.GRPOModel
    which implements group-relative advantages, parallel rollout collection,
    action masking, and adaptive entropy coefficient.
    """

    def fit(self, data_dictionary: dict[str, Any], dk: FreqaiDataKitchen, **kwargs):
        """Train a GRPO model on the prepared environment."""

        grpo_config = GRPOConfig(
            group_size=self.rl_config.get("group_size", 4),
            learning_rate=self.rl_config.get("learning_rate", 1e-4),
            n_epochs=self.rl_config.get("n_epochs", 4),
            clip_range=self.rl_config.get("clip_range", 0.2),
            entropy_coef=self.rl_config.get("entropy_coef", 0.02),
            net_arch=self.net_arch,
            gamma=self.rl_config.get("gamma", 0.99),
            n_workers=self.rl_config.get("n_workers", 0),
        )

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = GRPOModel(env=self.train_env, config=grpo_config, device=device)

        max_iterations = self.rl_config.get("max_iterations", 100)
        train_df = data_dictionary["train_features"]
        total_timesteps = len(train_df) * grpo_config.group_size * max_iterations

        logger.info(
            f"GRPO fit: {len(train_df)} bars, {max_iterations} iterations, "
            f"group_size={grpo_config.group_size}, arch={self.net_arch}"
        )

        model.learn(
            total_timesteps=total_timesteps,
            max_iterations=max_iterations,
            checkpoint_dir=str(dk.data_path),
        )

        # Save model to FreqAI data path for reload
        model.save(str(dk.data_path / f"{dk.model_filename}_model"))

        return model

    class MyRLEnv(Base5ActionRLEnv):
        """Optimus 4-component reward: normalized PnL + DSR + drawdown + cost."""

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self._prev_pnl: float = 0.0
            self._dsr_A: float = 0.0
            self._dsr_B: float = 0.0
            self._pnl_running_mean: float = 0.0
            self._pnl_running_var: float = 1e-4

        def reset(self, seed=None):
            result = super().reset(seed=seed)
            self._prev_pnl = 0.0
            self._dsr_A = 0.0
            self._dsr_B = 0.0
            self._pnl_running_mean = 0.0
            self._pnl_running_var = 1e-4
            return result

        def calculate_reward(self, action: int) -> float:
            if not self._is_valid(action):
                return -0.02

            pnl = self.get_unrealized_profit()
            pnl_change = pnl - self._prev_pnl
            self._prev_pnl = pnl if self._position != Positions.Neutral else 0.0

            reward = 0.0

            # 1. Running-normalized PnL change
            self._pnl_running_mean = 0.99 * self._pnl_running_mean + 0.01 * pnl_change
            self._pnl_running_var = (
                0.99 * self._pnl_running_var
                + 0.01 * (pnl_change - self._pnl_running_mean) ** 2
            )
            norm_pnl = (pnl_change - self._pnl_running_mean) / (
                np.sqrt(self._pnl_running_var) + 1e-8
            )
            reward += 1.0 * norm_pnl

            # 2. Differential Sharpe Ratio
            eta = 0.01
            self._dsr_A += eta * (pnl_change - self._dsr_A)
            self._dsr_B += eta * (pnl_change**2 - self._dsr_B)
            denom = (self._dsr_B - self._dsr_A**2) ** 1.5
            if abs(denom) > 1e-10:
                dsr = (
                    self._dsr_B * (pnl_change - self._dsr_A)
                    - 0.5 * self._dsr_A * (pnl_change**2 - self._dsr_B)
                ) / denom
                reward += 0.3 * float(np.clip(dsr, -1.0, 1.0))

            # 3. Drawdown penalty
            if self._total_profit < 1.0:
                drawdown = 1.0 - self._total_profit
                if drawdown > 0.03:
                    reward -= 0.2 * (drawdown**2)

            # 4. Transaction cost
            if action in (
                Actions.Long_enter.value, Actions.Short_enter.value,
                Actions.Long_exit.value, Actions.Short_exit.value,
            ):
                if self.is_tradesignal(action):
                    reward -= 0.05

            return float(np.clip(reward, -3.0, 3.0))
