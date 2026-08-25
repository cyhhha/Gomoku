"""A compact AlphaZero-style residual policy-value network."""

from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn

from gomoku.encoding import FEATURE_PLANE_COUNT


@dataclass(frozen=True, slots=True)
class ModelConfig:
    board_size: int = 15
    input_planes: int = FEATURE_PLANE_COUNT
    channels: int = 64
    residual_blocks: int = 4
    value_hidden_size: int = 128

    def as_dict(self) -> dict[str, int]:
        return asdict(self)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, inputs: Tensor) -> Tensor:
        residual = inputs
        outputs = self.relu(self.bn1(self.conv1(inputs)))
        outputs = self.bn2(self.conv2(outputs))
        return self.relu(outputs + residual)


class PolicyValueNetwork(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config

        self.stem = nn.Sequential(
            nn.Conv2d(
                config.input_planes,
                config.channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(config.channels),
            nn.ReLU(inplace=True),
        )
        self.trunk = nn.Sequential(
            *[
                ResidualBlock(config.channels)
                for _ in range(config.residual_blocks)
            ]
        )

        self.policy_head = nn.Sequential(
            nn.Conv2d(config.channels, 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(2),
            nn.ReLU(inplace=True),
            nn.Conv2d(2, 1, kernel_size=1),
        )

        self.value_conv = nn.Sequential(
            nn.Conv2d(config.channels, 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(1),
            nn.ReLU(inplace=True),
        )
        self.value_head = nn.Sequential(
            nn.Linear(config.board_size * config.board_size, config.value_hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(config.value_hidden_size, 1),
            nn.Tanh(),
        )

        self.apply(_initialize_weights)
        _initialize_output_layer(self.policy_head[-1])
        _initialize_output_layer(self.value_head[-2])

    def forward(self, inputs: Tensor) -> tuple[Tensor, Tensor]:
        trunk = self.trunk(self.stem(inputs))
        policy_logits = self.policy_head(trunk).flatten(start_dim=1)
        value = self.value_head(self.value_conv(trunk).flatten(start_dim=1))
        return policy_logits, value.squeeze(dim=1)


def _initialize_weights(module: nn.Module) -> None:
    if isinstance(module, nn.Conv2d | nn.Linear):
        nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def _initialize_output_layer(module: nn.Module) -> None:
    nn.init.zeros_(module.weight)
    if module.bias is not None:
        nn.init.zeros_(module.bias)
