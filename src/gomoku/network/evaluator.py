"""Use a PyTorch policy-value network behind the MCTS evaluator interface."""

import numpy as np
import torch

from gomoku.encoding import encode_state
from gomoku.game import GameState
from gomoku.network.model import PolicyValueNetwork
from gomoku.search import Evaluation


class TorchEvaluator:
    def __init__(
        self,
        model: PolicyValueNetwork,
        device: torch.device,
        *,
        value_scale: float = 1.0,
    ) -> None:
        self.model = model.to(device)
        self.device = device
        self.value_scale = value_scale

    @torch.inference_mode()
    def evaluate(self, state: GameState) -> Evaluation:
        self.model.eval()
        features = torch.from_numpy(encode_state(state)).unsqueeze(0)
        policy_logits, value = self.model(features.to(self.device))
        return Evaluation(
            policy_logits=np.asarray(
                policy_logits[0].detach().cpu().numpy(),
                dtype=np.float32,
            ),
            value=float(value[0].detach().cpu()) * self.value_scale,
        )
