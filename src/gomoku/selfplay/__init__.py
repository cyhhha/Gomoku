"""Generate training examples by letting MCTS play both sides."""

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
