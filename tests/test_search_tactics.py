from gomoku.encoding import move_to_action
from gomoku.game import Move, new_game, play
from gomoku.search import (
    MCTS,
    MCTSConfig,
    UniformEvaluator,
    fork_creating_action_mask,
    two_ply_tactical_action_mask,
)


def _screenshot_position_before_black_error():
    state = new_game()
    for move in (
        Move(1, 2),
        Move(1, 4),
        Move(1, 3),
        Move(2, 3),
        Move(2, 2),
        Move(3, 2),
    ):
        state = play(state, move)
    return state


def test_detects_screenshot_open_four_fork() -> None:
    state = _screenshot_position_before_black_error()
    white_fork = Move(4, 1)
    action = move_to_action(white_fork, state.board_size)

    forks = fork_creating_action_mask(state, state.current_player.opponent)
    forced = two_ply_tactical_action_mask(state)

    assert forks.nonzero()[0].tolist() == [action]
    assert forced.nonzero()[0].tolist() == [action]


def test_mcts_blocks_screenshot_open_four_fork() -> None:
    state = _screenshot_position_before_black_error()
    search = MCTS(
        UniformEvaluator(),
        MCTSConfig(
            num_simulations=16,
            force_immediate_tactics=True,
            force_two_ply_tactics=True,
        ),
    )

    result = search.search(state)

    assert result.best_move == Move(4, 1)
