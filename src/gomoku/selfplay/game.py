"""Single-process AlphaZero self-play game generation."""

from dataclasses import dataclass
from time import monotonic

import numpy as np
from numpy.typing import NDArray

from gomoku.encoding import action_to_move, encode_state
from gomoku.game import GameOutcome, GameState, Move, Player, new_game, play
from gomoku.search import MCTS


@dataclass(frozen=True, slots=True)
class TrainingSample:
    features: NDArray[np.float32]
    policy: NDArray[np.float32]
    value: float


@dataclass(frozen=True, slots=True)
class SelfPlayConfig:
    board_size: int = 15
    win_length: int = 5
    temperature_moves: int = 20
    temperature: float = 1.0
    add_root_noise: bool = True


@dataclass(frozen=True, slots=True)
class SelfPlayGame:
    samples: tuple[TrainingSample, ...]
    moves: tuple[Move, ...]
    outcome: GameOutcome
    duration_seconds: float


class SelfPlayDeadlineExceeded(RuntimeError):
    """Raised between moves so an unfinished game can be safely discarded."""


def generate_self_play_game(
    mcts: MCTS,
    config: SelfPlayConfig,
    rng: np.random.Generator,
    *,
    initial_state: GameState | None = None,
    deadline: float | None = None,
) -> SelfPlayGame:
    """Play one complete game and label every position with its final result."""

    started_at = monotonic()
    state = initial_state or new_game(config.board_size, config.win_length)
    if state.board_size != config.board_size or state.win_length != config.win_length:
        raise ValueError("initial state does not match self-play configuration")
    if state.is_terminal:
        raise ValueError("initial self-play state cannot be terminal")
    pending_samples: list[tuple[NDArray[np.float32], NDArray[np.float32], Player]] = []
    moves: list[Move] = []

    while not state.is_terminal:
        if deadline is not None and monotonic() >= deadline:
            raise SelfPlayDeadlineExceeded

        result = mcts.search(
            state,
            add_root_noise=config.add_root_noise,
            rng=rng,
        )
        temperature = (
            config.temperature
            if state.move_count < config.temperature_moves
            else 0.0
        )
        policy = result.visit_distribution(temperature)
        action = int(rng.choice(policy.size, p=policy))

        pending_samples.append(
            (encode_state(state), policy, state.current_player)
        )
        move = action_to_move(action, state.board_size)
        moves.append(move)
        state = play(state, move)

    samples = tuple(
        TrainingSample(
            features=features,
            policy=policy,
            value=state.outcome.value_for(player),
        )
        for features, policy, player in pending_samples
    )
    return SelfPlayGame(
        samples=samples,
        moves=tuple(moves),
        outcome=state.outcome,
        duration_seconds=monotonic() - started_at,
    )
