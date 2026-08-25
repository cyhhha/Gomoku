"""Small, exact tactical constraints for search expansion."""

from dataclasses import replace

import numpy as np

from gomoku.encoding import move_to_action
from gomoku.game import GameState, Player, legal_moves, play

_LINE_DIRECTIONS = (
    (0, 1),
    (1, 0),
    (1, 1),
    (1, -1),
)


def immediate_winning_action_mask(
    state: GameState,
    player: Player,
) -> np.ndarray:
    """Return empty points where ``player`` would win in one move."""

    winning = np.zeros(state.board.size, dtype=np.bool_)
    if state.is_terminal:
        return winning

    for row, column in np.argwhere(state.board == 0):
        if _would_complete_line(
            state,
            int(row),
            int(column),
            player,
        ):
            winning[int(row) * state.board_size + int(column)] = True
    return winning


def tactical_action_mask(state: GameState) -> np.ndarray:
    """Prefer an immediate win, otherwise require blocking an immediate loss."""

    winning = immediate_winning_action_mask(state, state.current_player)
    if winning.any():
        return winning

    blocking = immediate_winning_action_mask(
        state,
        state.current_player.opponent,
    )
    if blocking.any():
        return blocking

    return np.asarray(state.board == 0, dtype=np.bool_).reshape(-1)


def two_ply_tactical_action_mask(state: GameState) -> np.ndarray:
    """Add exact one-move forks to immediate win and defense constraints."""

    winning = immediate_winning_action_mask(state, state.current_player)
    if winning.any():
        return winning

    blocking = immediate_winning_action_mask(
        state,
        state.current_player.opponent,
    )
    if blocking.any():
        return blocking

    forcing = fork_creating_action_mask(state, state.current_player)
    if forcing.any():
        return forcing

    fork_blocks = fork_creating_action_mask(
        state,
        state.current_player.opponent,
    )
    if fork_blocks.any():
        return fork_blocks

    return np.asarray(state.board == 0, dtype=np.bool_).reshape(-1)


def fork_creating_action_mask(
    state: GameState,
    player: Player,
) -> np.ndarray:
    """Return moves that safely create at least two immediate winning points."""

    forcing = np.zeros(state.board.size, dtype=np.bool_)
    if state.is_terminal:
        return forcing

    probe = replace(state, current_player=player)
    for move in legal_moves(probe):
        next_state = play(probe, move)
        if next_state.is_terminal:
            continue
        if immediate_winning_action_mask(next_state, player.opponent).any():
            continue
        future_wins = immediate_winning_action_mask(next_state, player)
        if int(future_wins.sum()) >= 2:
            forcing[move_to_action(move, state.board_size)] = True
    return forcing


def _would_complete_line(
    state: GameState,
    row: int,
    column: int,
    player: Player,
) -> bool:
    for row_step, column_step in _LINE_DIRECTIONS:
        length = 1
        length += _count_stones(
            state,
            row + row_step,
            column + column_step,
            row_step,
            column_step,
            player,
        )
        length += _count_stones(
            state,
            row - row_step,
            column - column_step,
            -row_step,
            -column_step,
            player,
        )
        if length >= state.win_length:
            return True
    return False


def _count_stones(
    state: GameState,
    row: int,
    column: int,
    row_step: int,
    column_step: int,
    player: Player,
) -> int:
    count = 0
    while (
        0 <= row < state.board_size
        and 0 <= column < state.board_size
        and state.board[row, column] == player.value
    ):
        count += 1
        row += row_step
        column += column_step
    return count
