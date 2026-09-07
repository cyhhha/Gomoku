"""在棋盘坐标与一维策略动作之间进行转换。"""

import numpy as np
from numpy.typing import NDArray

from gomoku.game import GameState, Move

ActionMask = NDArray[np.bool_]


def move_to_action(move: Move, board_size: int) -> int:
    """将棋盘坐标映射为按行优先排列的策略索引。"""

    return move.row * board_size + move.column


def action_to_move(action: int, board_size: int) -> Move:
    """将按行优先排列的策略索引还原为棋盘坐标。"""

    row, column = divmod(action, board_size)
    return Move(row=row, column=column)


def legal_action_mask(state: GameState) -> ActionMask:
    """返回一维掩码，其中值为真的位置表示合法策略动作。"""

    if state.is_terminal:
        return np.zeros(state.board.size, dtype=np.bool_)
    return np.asarray(state.board == 0, dtype=np.bool_).reshape(-1)
