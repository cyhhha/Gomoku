"""Save and restore complete local training state."""

from pathlib import Path
from typing import Any

import torch

from gomoku.network import ModelConfig, PolicyValueNetwork
from gomoku.training.trainer import Trainer


def save_checkpoint(
    path: Path,
    trainer: Trainer,
    *,
    generation: int,
    experiment_config: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "model_config": trainer.model.config.as_dict(),
            "model_state": {
                key: value.detach().cpu()
                for key, value in trainer.model.state_dict().items()
            },
            "optimizer_state": trainer.optimizer.state_dict(),
            "generation": generation,
            "global_step": trainer.global_step,
            "experiment_config": experiment_config,
            "torch_rng_state": torch.get_rng_state(),
        },
        temporary_path,
    )
    temporary_path.replace(path)


def load_model(
    path: Path,
    device: torch.device,
) -> tuple[PolicyValueNetwork, dict[str, Any]]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = PolicyValueNetwork(ModelConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    return model, checkpoint


def restore_trainer(path: Path, trainer: Trainer) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location=trainer.device, weights_only=False)
    trainer.model.load_state_dict(checkpoint["model_state"])
    trainer.optimizer.load_state_dict(checkpoint["optimizer_state"])
    trainer.global_step = int(checkpoint["global_step"])
    torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
    return checkpoint
