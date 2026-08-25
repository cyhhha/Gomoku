"""Optimize a policy-value network from replay samples."""

from dataclasses import dataclass
from time import monotonic

import numpy as np
import torch
from torch import nn

from gomoku.network import PolicyValueNetwork
from gomoku.training.data import ReplayBuffer


@dataclass(frozen=True, slots=True)
class TrainerConfig:
    batch_size: int = 128
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    gradient_clip_norm: float = 5.0


@dataclass(frozen=True, slots=True)
class TrainMetrics:
    completed_steps: int
    policy_loss: float
    value_loss: float
    total_loss: float


class Trainer:
    def __init__(
        self,
        model: PolicyValueNetwork,
        config: TrainerConfig,
        device: torch.device,
    ) -> None:
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        self.global_step = 0

    def train(
        self,
        replay: ReplayBuffer,
        num_steps: int,
        rng: np.random.Generator,
        *,
        deadline: float | None = None,
    ) -> TrainMetrics:
        self.model.train()
        totals = np.zeros(3, dtype=np.float64)
        completed_steps = 0

        for _ in range(num_steps):
            if deadline is not None and monotonic() >= deadline:
                break

            features, target_policy, target_value = replay.sample_batch(
                self.config.batch_size,
                rng,
            )
            feature_tensor = torch.from_numpy(features).to(self.device)
            policy_tensor = torch.from_numpy(target_policy).to(self.device)
            value_tensor = torch.from_numpy(target_value).to(self.device)

            logits, predicted_value = self.model(feature_tensor)
            policy_loss = -(
                policy_tensor * torch.log_softmax(logits, dim=1)
            ).sum(dim=1).mean()
            value_loss = nn.functional.mse_loss(predicted_value, value_tensor)
            total_loss = policy_loss + value_loss

            self.optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.gradient_clip_norm,
            )
            self.optimizer.step()

            totals += (
                float(policy_loss.detach()),
                float(value_loss.detach()),
                float(total_loss.detach()),
            )
            completed_steps += 1
            self.global_step += 1

        averages = totals / max(completed_steps, 1)
        return TrainMetrics(
            completed_steps=completed_steps,
            policy_loss=float(averages[0]),
            value_loss=float(averages[1]),
            total_loss=float(averages[2]),
        )
