import numpy as np
import pytest

from gomoku.game import (
    GameOutcome,
    IllegalMoveError,
    Move,
    Player,
    is_legal,
    new_game,
    play,
)


def test_new_game_is_an_empty_read_only_board() -> None:
    state = new_game()

    assert state.board.shape == (15, 15)
    assert np.count_nonzero(state.board) == 0
    assert state.current_player is Player.BLACK
    assert not state.is_terminal
    assert not state.board.flags.writeable


def test_play_returns_a_new_state_and_rejects_repeated_move() -> None:
    initial = new_game()
    move = Move(7, 7)

    next_state = play(initial, move)

    assert initial.board[7, 7] == 0
    assert next_state.board[7, 7] == Player.BLACK
    assert next_state.current_player is Player.WHITE
    assert not is_legal(next_state, move)
    with pytest.raises(IllegalMoveError):
        play(next_state, move)


@pytest.mark.parametrize(
    "black_moves",
    [
        [Move(2, column) for column in range(1, 6)],
        [Move(row, 2) for row in range(1, 6)],
        [Move(index, index) for index in range(1, 6)],
        [Move(index, 6 - index) for index in range(1, 6)],
    ],
)
def test_black_wins_in_each_line_direction(black_moves: list[Move]) -> None:
    state = new_game(board_size=7)
    white_candidates = [
        Move(row, column)
        for row in (6, 0)
        for column in range(7)
        if Move(row, column) not in black_moves
    ]

    for index, black_move in enumerate(black_moves):
        state = play(state, black_move)
        if index < len(black_moves) - 1:
            state = play(state, white_candidates[index])

    assert state.outcome is GameOutcome.BLACK_WIN
    assert state.current_player is Player.WHITE
    assert state.outcome.value_for(Player.BLACK) == 1.0
    assert state.outcome.value_for(Player.WHITE) == -1.0


def test_a_bridging_move_can_make_an_overline() -> None:
    state = new_game(board_size=7)
    black_moves = [Move(3, column) for column in (0, 1, 3, 4, 5)]
    white_moves = [Move(0, 0), Move(0, 2), Move(0, 4), Move(6, 1), Move(6, 3)]

    for black_move, white_move in zip(black_moves, white_moves, strict=True):
        state = play(state, black_move)
        state = play(state, white_move)

    assert state.outcome is GameOutcome.ONGOING

    state = play(state, Move(3, 2))

    assert state.outcome is GameOutcome.BLACK_WIN


def test_full_board_without_a_winner_is_a_draw() -> None:
    state = new_game(board_size=3, win_length=3)
    moves = [
        Move(0, 0),
        Move(0, 1),
        Move(0, 2),
        Move(1, 1),
        Move(1, 0),
        Move(1, 2),
        Move(2, 1),
        Move(2, 0),
        Move(2, 2),
    ]

    for move in moves:
        state = play(state, move)

    assert state.outcome is GameOutcome.DRAW
    assert state.outcome.value_for(Player.BLACK) == 0.0
    assert state.outcome.value_for(Player.WHITE) == 0.0
