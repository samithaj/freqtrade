"""FreqAI ReinforcementLearner for Optimus Discrete SAC (Christodoulou 2019).

Off-policy RL with dual critics, replay buffer, and auto-tuned entropy temperature.
Bypasses SB3 — uses optimus.rl.sac_trainer.SACTrainer directly.

Usage:
    "freqaimodel": "ReinforcementLearnerSAC"
    "rl_config": {
        "model_type": "SAC",
        "total_steps": 200000,
        "warmup_steps": 10000,
        "batch_size": 256,
        "buffer_size": 500000,
        "learning_rate": 3e-4,
        "lr_critic": 3e-4,
        "lr_alpha": 3e-4,
        "gamma": 0.99,
        "tau": 0.005,
        "target_entropy_ratio": 0.5,
        "update_every": 4,
        "gradient_steps": 1,
        "net_arch": [64, 64],
        "drop_ohlc_from_features": true,
        "model_reward_parameters": {"rr": 1.0, "profit_aim": 0.025}
    }
"""

import logging
from typing import Any

import torch
from pandas import DataFrame

from freqtrade.freqai.data_kitchen import FreqaiDataKitchen
from freqtrade.freqai.RL.ReinforcementLearnerGRPO import ReinforcementLearnerGRPO

from optimus.rl.sac_trainer import SACConfig, SACTrainer

logger = logging.getLogger(__name__)


class ReinforcementLearnerSAC(ReinforcementLearnerGRPO):
    """
    Discrete SAC learner for FreqAI.

    Inherits the reward environment (MyRLEnv) and shared infrastructure from
    ReinforcementLearnerGRPO. Only overrides fit() to train SAC instead of GRPO.
    """

    def fit(self, data_dictionary: dict[str, Any], dk: FreqaiDataKitchen, **kwargs):
        """Train a Discrete SAC model on the prepared environment."""

        lr = self.rl_config.get("learning_rate", 3e-4)

        sac_config = SACConfig(
            lr_actor=lr,
            lr_critic=self.rl_config.get("lr_critic", lr),
            lr_alpha=self.rl_config.get("lr_alpha", lr),
            gamma=self.rl_config.get("gamma", 0.99),
            tau=self.rl_config.get("tau", 0.005),
            batch_size=self.rl_config.get("batch_size", 256),
            buffer_size=self.rl_config.get("buffer_size", 500_000),
            warmup_steps=self.rl_config.get("warmup_steps", 10_000),
            target_entropy_ratio=self.rl_config.get("target_entropy_ratio", 0.5),
            net_arch=self.net_arch,
            update_every=self.rl_config.get("update_every", 4),
            gradient_steps=self.rl_config.get("gradient_steps", 1),
        )

        device = "cuda" if torch.cuda.is_available() else "cpu"
        trainer = SACTrainer(env=self.train_env, config=sac_config, device=device)

        total_steps = self.rl_config.get("total_steps", 200_000)
        train_df = data_dictionary["train_features"]

        logger.info(
            f"SAC fit: {len(train_df)} bars, {total_steps} steps, "
            f"warmup={sac_config.warmup_steps}, batch={sac_config.batch_size}, "
            f"arch={self.net_arch}"
        )

        trainer.learn(
            total_steps=total_steps,
            checkpoint_dir=str(dk.data_path),
        )

        # Save model to FreqAI data path for reload
        trainer.save(str(dk.data_path / f"{dk.model_filename}_model"))

        return trainer
