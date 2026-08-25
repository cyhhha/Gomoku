"""Translate between board coordinates and flat policy actions."""

import numpy as np
from numpy.typing import NDArray

from gomoku.game import GameState, Move

ActionMask = NDArray[np.bool_]


def move_to_action(move: Move, board_size: int) -> int:
    """Map a board coordinate to its row-major policy index."""

    return move.row * board_size + move.column


def action_to_move(action: int, board_size: int) -> Move:
    """Map a row-major policy index back to a board coordinate."""

    row, column = divmod(action, board_size)
    return Move(row=row, column=column)


def legal_action_mask(state: GameState) -> ActionMask:
    """Return a flat mask whose true entries are legal policy actions."""

    if state.is_terminal:
        return np.zeros(state.board.size, dtype=np.bool_)
    return np.asarray(state.board == 0, dtype=np.bool_).reshape(-1)
