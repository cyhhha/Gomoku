"""树搜索所使用的策略价值接口边界。"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from gomoku.game import GameState

PolicyLogits = NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class Evaluation:
    """从当前行棋方视角给出的策略逻辑值与局面价值。"""

    policy_logits: PolicyLogits
    value: float


class Evaluator(Protocol):
    """能够评估非终局游戏状态的对象。"""

    def evaluate(self, state: GameState) -> Evaluation:
        """估算动作偏好以及当前行棋方的局面价值。"""


class UniformEvaluator:
    """不具备落子优劣知识的中性基线评估器。"""

    def evaluate(self, state: GameState) -> Evaluation:
        return Evaluation(
            policy_logits=np.zeros(state.board.size, dtype=np.float32),
            value=0.0,
        )
