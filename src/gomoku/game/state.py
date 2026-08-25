"""Immutable snapshots of a game position."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from gomoku.game.types import GameOutcome, Move, Player

Board = NDArray[np.int8]


@dataclass(frozen=True, slots=True, eq=False)
class GameState:
    """Everything needed to continue a game from one position."""

    board: Board
    current_player: Player
    last_move: Move | None
    move_count: int
    outcome: GameOutcome
    win_length: int

    def __post_init__(self) -> None:
        board = np.array(self.board, dtype=np.int8, copy=True)

        if board.ndim != 2 or board.shape[0] != board.shape[1]:
            raise ValueError("board must be a square two-dimensional array")
        if not np.isin(board, (-1, 0, 1)).all():
            raise ValueError("board cells must contain only -1, 0, or 1")

        board.setflags(write=False)
        object.__setattr__(self, "board", board)

    @property
    def board_size(self) -> int:
        return int(self.board.shape[0])

    @property
    def is_terminal(self) -> bool:
        return self.outcome is not GameOutcome.ONGOING

    def contains(self, move: Move) -> bool:
        return (
            0 <= move.row < self.board.shape[0]
            and 0 <= move.column < self.board.shape[1]
        )
