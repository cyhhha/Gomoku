"""Alternate colors and measure one player's score against another."""

from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import Protocol, Sequence

import numpy as np

from gomoku.encoding import action_to_move, legal_action_mask
from gomoku.game import GameOutcome, GameState, Move, Player, new_game, play
from gomoku.search import MCTS


class MoveSelector(Protocol):
    def select_move(self, state: GameState, rng: np.random.Generator) -> Move:
        """Choose one legal move for the state's current player."""


class MCTSPlayer:
    def __init__(self, mcts: MCTS) -> None:
        self.mcts = mcts

    def select_move(self, state: GameState, rng: np.random.Generator) -> Move:
        result = self.mcts.search(state)
        if result.best_move is None:
            raise RuntimeError("MCTS returned no move for a non-terminal state")
        return result.best_move


class RandomPlayer:
    def select_move(self, state: GameState, rng: np.random.Generator) -> Move:
        legal_actions = np.flatnonzero(legal_action_mask(state))
        action = int(rng.choice(legal_actions))
        return action_to_move(action, state.board_size)


@dataclass(frozen=True, slots=True)
class ArenaResult:
    games: int
    wins: int
    losses: int
    draws: int
    black_wins: int = 0
    black_losses: int = 0
    black_draws: int = 0
    white_wins: int = 0
    white_losses: int = 0
    white_draws: int = 0

    @property
    def score_rate(self) -> float:
        if self.games == 0:
            return 0.0
        return (self.wins + 0.5 * self.draws) / self.games

    @property
    def black_score_rate(self) -> float:
        games = self.black_wins + self.black_losses + self.black_draws
        if games == 0:
            return 0.0
        return (self.black_wins + 0.5 * self.black_draws) / games

    @property
    def white_score_rate(self) -> float:
        games = self.white_wins + self.white_losses + self.white_draws
        if games == 0:
            return 0.0
        return (self.white_wins + 0.5 * self.white_draws) / games


def evaluate_players(
    candidate: MoveSelector,
    opponent: MoveSelector,
    *,
    games: int,
    board_size: int,
    win_length: int,
    rng: np.random.Generator,
    deadline: float | None = None,
) -> ArenaResult:
    outcomes: list[tuple[Player, GameOutcome]] = []

    for game_index in range(games):
        if deadline is not None and monotonic() >= deadline:
            break

        candidate_color = Player.BLACK if game_index % 2 == 0 else Player.WHITE
        state = new_game(board_size, win_length)
        final_state = _play_game(state, candidate, opponent, candidate_color, rng)
        outcomes.append((candidate_color, final_state.outcome))

    return _summarize_outcomes(outcomes)


def evaluate_players_paired(
    candidate: MoveSelector,
    opponent: MoveSelector,
    *,
    games: int,
    board_size: int,
    win_length: int,
    opening_moves: int,
    openings: Sequence[GameState] | None = None,
    rng: np.random.Generator,
    deadline: float | None = None,
) -> ArenaResult:
    """Evaluate both players from identical random openings with colors swapped."""

    if games <= 0 or games % 2 != 0:
        raise ValueError("paired evaluation requires a positive even game count")
    if opening_moves < 0:
        raise ValueError("opening_moves cannot be negative")

    outcomes: list[tuple[Player, GameOutcome]] = []
    opening_order = (
        rng.permutation(len(openings)).tolist()
        if openings
        else []
    )
    for pair_index in range(games // 2):
        if openings:
            if pair_index and pair_index % len(opening_order) == 0:
                opening_order = rng.permutation(len(openings)).tolist()
            opening = openings[opening_order[pair_index % len(opening_order)]]
        else:
            opening = _random_opening(
                board_size,
                win_length,
                opening_moves,
                rng,
            )
        for candidate_color in (Player.BLACK, Player.WHITE):
            if deadline is not None and monotonic() >= deadline:
                return _summarize_outcomes(outcomes)
            final_state = _play_game(
                opening,
                candidate,
                opponent,
                candidate_color,
                rng,
            )
            outcomes.append((candidate_color, final_state.outcome))

    return _summarize_outcomes(outcomes)


def load_openings(
    path: Path,
    *,
    board_size: int,
    win_length: int,
) -> tuple[GameState, ...]:
    """Load Gomocup-style center-offset opening move sequences."""

    openings = []
    center = board_size // 2
    with path.open(encoding="utf-8") as opening_file:
        for line_number, raw_line in enumerate(opening_file, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            state = new_game(board_size, win_length)
            for token in line.split():
                try:
                    x_text, y_text = token.split(",", maxsplit=1)
                    move = Move(
                        row=int(y_text) + center,
                        column=int(x_text) + center,
                    )
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"invalid opening token at {path}:{line_number}: {token}"
                    ) from error
                if not state.contains(move) or state.board[move.row, move.column] != 0:
                    raise ValueError(
                        f"illegal opening move at {path}:{line_number}: {token}"
                    )
                state = play(state, move)
                if state.is_terminal:
                    raise ValueError(
                        f"opening is already terminal at {path}:{line_number}"
                    )
            openings.append(state)
    if not openings:
        raise ValueError(f"opening file contains no positions: {path}")
    return tuple(openings)


def _random_opening(
    board_size: int,
    win_length: int,
    opening_moves: int,
    rng: np.random.Generator,
) -> GameState:
    state = new_game(board_size, win_length)
    center = board_size // 2
    radius = min(3, center)
    candidates = [
        Move(row=row, column=column)
        for row in range(center - radius, center + radius + 1)
        for column in range(center - radius, center + radius + 1)
    ]

    for _ in range(opening_moves):
        legal_candidates = [
            move
            for move in candidates
            if state.board[move.row, move.column] == 0
        ]
        if not legal_candidates:
            break
        move = legal_candidates[int(rng.integers(len(legal_candidates)))]
        state = play(state, move)
        if state.is_terminal:
            break
    return state


def _play_game(
    state: GameState,
    candidate: MoveSelector,
    opponent: MoveSelector,
    candidate_color: Player,
    rng: np.random.Generator,
) -> GameState:
    while not state.is_terminal:
        selector = candidate if state.current_player is candidate_color else opponent
        state = play(state, selector.select_move(state, rng))
    return state


def _summarize_outcomes(
    outcomes: list[tuple[Player, GameOutcome]],
) -> ArenaResult:
    wins = losses = draws = 0
    black_wins = black_losses = black_draws = 0
    white_wins = white_losses = white_draws = 0

    for candidate_color, outcome in outcomes:
        if outcome is GameOutcome.DRAW:
            draws += 1
            if candidate_color is Player.BLACK:
                black_draws += 1
            else:
                white_draws += 1
        elif outcome.winner is candidate_color:
            wins += 1
            if candidate_color is Player.BLACK:
                black_wins += 1
            else:
                white_wins += 1
        else:
            losses += 1
            if candidate_color is Player.BLACK:
                black_losses += 1
            else:
                white_losses += 1

    return ArenaResult(
        games=len(outcomes),
        wins=wins,
        losses=losses,
        draws=draws,
        black_wins=black_wins,
        black_losses=black_losses,
        black_draws=black_draws,
        white_wins=white_wins,
        white_losses=white_losses,
        white_draws=white_draws,
    )
