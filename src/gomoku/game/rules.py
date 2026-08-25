"""Rules for creating positions, validating moves, and detecting game results."""

import numpy as np

from gomoku.game.state import GameState
from gomoku.game.types import GameOutcome, IllegalMoveError, Move, Player

DEFAULT_BOARD_SIZE = 15
DEFAULT_WIN_LENGTH = 5

_LINE_DIRECTIONS = (
    (0, 1),
    (1, 0),
    (1, 1),
    (1, -1),
)


def new_game(
    board_size: int = DEFAULT_BOARD_SIZE,
    win_length: int = DEFAULT_WIN_LENGTH,
) -> GameState:
    """Create an empty position with Black to play."""

    return GameState(
        board=np.zeros((board_size, board_size), dtype=np.int8),
        current_player=Player.BLACK,
        last_move=None,
        move_count=0,
        outcome=GameOutcome.ONGOING,
        win_length=win_length,
    )


def is_legal(state: GameState, move: Move) -> bool:
    """Return whether a move may be played on a position."""

    return (
        not state.is_terminal
        and state.contains(move)
        and state.board[move.row, move.column] == 0
    )


def legal_moves(state: GameState) -> list[Move]:
    """List all legal moves in row-major order."""

    if state.is_terminal:
        return []

    return [
        Move(row=int(row), column=int(column))
        for row, column in np.argwhere(state.board == 0)
    ]


def play(state: GameState, move: Move) -> GameState:
    """Play one move and return a new state without changing the old state."""

    _raise_if_illegal(state, move)

    board = state.board.copy()
    board[move.row, move.column] = state.current_player.value
    move_count = state.move_count + 1

    if _is_winning_move(
        board,
        move,
        state.current_player,
        state.win_length,
    ):
        outcome = (
            GameOutcome.BLACK_WIN
            if state.current_player is Player.BLACK
            else GameOutcome.WHITE_WIN
        )
    elif move_count == board.size:
        outcome = GameOutcome.DRAW
    else:
        outcome = GameOutcome.ONGOING

    return GameState(
        board=board,
        current_player=state.current_player.opponent,
        last_move=move,
        move_count=move_count,
        outcome=outcome,
        win_length=state.win_length,
    )


def _raise_if_illegal(state: GameState, move: Move) -> None:
    if state.is_terminal:
        raise IllegalMoveError("cannot play after the game has ended")
    if not state.contains(move):
        raise IllegalMoveError(f"move is outside the board: {move}")
    if state.board[move.row, move.column] != 0:
        raise IllegalMoveError(f"position is already occupied: {move}")


def _is_winning_move(
    board: np.ndarray,
    move: Move,
    player: Player,
    win_length: int,
) -> bool:
    for row_step, column_step in _LINE_DIRECTIONS:
        line_length = 1
        line_length += _count_stones(
            board,
            move,
            player,
            row_step,
            column_step,
        )
        line_length += _count_stones(
            board,
            move,
            player,
            -row_step,
            -column_step,
        )
        if line_length >= win_length:
            return True
    return False


def _count_stones(
    board: np.ndarray,
    move: Move,
    player: Player,
    row_step: int,
    column_step: int,
) -> int:
    row = move.row + row_step
    column = move.column + column_step
    count = 0

    while (
        0 <= row < board.shape[0]
        and 0 <= column < board.shape[1]
        and board[row, column] == player.value
    ):
        count += 1
        row += row_step
        column += column_step

    return count
