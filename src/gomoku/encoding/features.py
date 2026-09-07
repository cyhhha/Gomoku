"""将游戏状态编码为神经网络使用的空间输入平面。"""

import numpy as np
from numpy.typing import NDArray

from gomoku.game import GameState, Player

FEATURE_PLANE_COUNT = 4

Features = NDArray[np.float32]


def encode_state(state: GameState) -> Features:
    """从当前行棋方的视角编码一个局面。

    四个平面依次表示当前行棋方的棋子、对手的棋子、最后一步落子，
    以及当前行棋方是否为黑方。
    """

    board_size = state.board_size
    features = np.zeros(
        (FEATURE_PLANE_COUNT, board_size, board_size),
        dtype=np.float32,
    )

    features[0] = state.board == state.current_player.value
    features[1] = state.board == state.current_player.opponent.value

    if state.last_move is not None:
        features[2, state.last_move.row, state.last_move.column] = 1.0

    if state.current_player is Player.BLACK:
        features[3].fill(1.0)

    return features
