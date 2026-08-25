"""Encode a game state as spatial input planes for a neural network."""

import numpy as np
from numpy.typing import NDArray

from gomoku.game import GameState, Player

FEATURE_PLANE_COUNT = 4

Features = NDArray[np.float32]


def encode_state(state: GameState) -> Features:
    """Encode one position from the player-to-move's perspective.

    The four planes contain the current player's stones, the opponent's
    stones, the last move, and whether the current player is Black.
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
