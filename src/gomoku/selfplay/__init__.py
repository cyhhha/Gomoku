"""让 MCTS 执双方进行对弈，以生成训练样本。"""

from gomoku.selfplay.game import (
    SelfPlayConfig,
    SelfPlayDeadlineExceeded,
    SelfPlayGame,
    TrainingSample,
    generate_self_play_game,
)

__all__ = [
    "SelfPlayConfig",
    "SelfPlayDeadlineExceeded",
    "SelfPlayGame",
    "TrainingSample",
    "generate_self_play_game",
]
