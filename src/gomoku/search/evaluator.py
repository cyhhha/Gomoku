"""The policy-value boundary used by tree search."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from gomoku.game import GameState

PolicyLogits = NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class Evaluation:
    """Policy logits and value from the player-to-move's perspective."""

    policy_logits: PolicyLogits
    value: float


class Evaluator(Protocol):
    """Anything capable of evaluating a non-terminal game state."""

    def evaluate(self, state: GameState) -> Evaluation:
        """Estimate action preferences and the current player's value."""


class UniformEvaluator:
    """A neutral baseline that has no knowledge of good or bad moves."""

    def evaluate(self, state: GameState) -> Evaluation:
        return Evaluation(
            policy_logits=np.zeros(state.board.size, dtype=np.float32),
            value=0.0,
        )
