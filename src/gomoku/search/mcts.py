"""PUCT Monte Carlo tree search with observable root statistics."""

from dataclasses import dataclass, field
from math import sqrt

import numpy as np

from gomoku.encoding import action_to_move, legal_action_mask
from gomoku.game import GameState, Move, play
from gomoku.search.evaluator import Evaluator
from gomoku.search.tactics import tactical_action_mask, two_ply_tactical_action_mask


@dataclass(frozen=True, slots=True)
class MCTSConfig:
    """The two essential controls for a basic PUCT search."""

    num_simulations: int = 100
    c_puct: float = 1.5
    uniform_prior_mix: float = 0.0
    force_immediate_tactics: bool = False
    force_two_ply_tactics: bool = False

    def __post_init__(self) -> None:
        if self.num_simulations <= 0:
            raise ValueError("num_simulations must be positive")
        if self.c_puct <= 0:
            raise ValueError("c_puct must be positive")
        if not 0.0 <= self.uniform_prior_mix <= 1.0:
            raise ValueError("uniform_prior_mix must be between zero and one")


@dataclass(frozen=True, slots=True)
class ActionStats:
    """Search evidence for one legal action at the root."""

    action: int
    move: Move
    prior: float
    visit_count: int
    q_value: float


@dataclass(frozen=True, slots=True)
class SearchResult:
    """A search decision plus the evidence used to make it."""

    board_size: int
    root_value: float
    action_stats: tuple[ActionStats, ...]

    @property
    def best_action(self) -> int | None:
        if not self.action_stats:
            return None
        return max(self.action_stats, key=lambda item: item.visit_count).action

    @property
    def best_move(self) -> Move | None:
        if self.best_action is None:
            return None
        return action_to_move(self.best_action, self.board_size)

    def visit_distribution(self, temperature: float = 1.0) -> np.ndarray:
        """Convert visit counts into the policy target used by self-play."""

        if temperature < 0:
            raise ValueError("temperature cannot be negative")

        distribution = np.zeros(
            self.board_size * self.board_size,
            dtype=np.float32,
        )
        if not self.action_stats:
            return distribution

        if temperature == 0:
            distribution[self.best_action] = 1.0
            return distribution

        counts = np.asarray(
            [item.visit_count for item in self.action_stats],
            dtype=np.float64,
        )
        weights = np.power(counts, 1.0 / temperature)

        if weights.sum() == 0:
            weights = np.asarray(
                [item.prior for item in self.action_stats],
                dtype=np.float64,
            )

        weights /= weights.sum()
        for item, probability in zip(self.action_stats, weights, strict=True):
            distribution[item.action] = probability
        return distribution


@dataclass(slots=True)
class _Node:
    """Search statistics stored from this state's player perspective."""

    prior: float
    visit_count: int = 0
    value_sum: float = 0.0
    is_expanded: bool = False
    children: dict[int, "_Node"] = field(default_factory=dict)

    @property
    def mean_value(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count


class MCTS:
    """Run PUCT search without depending on a particular neural network."""

    def __init__(self, evaluator: Evaluator, config: MCTSConfig | None = None) -> None:
        self.evaluator = evaluator
        self.config = config or MCTSConfig()

    def search(
        self,
        root_state: GameState,
        *,
        add_root_noise: bool = False,
        rng: np.random.Generator | None = None,
    ) -> SearchResult:
        if root_state.is_terminal:
            return SearchResult(
                board_size=root_state.board_size,
                root_value=root_state.outcome.value_for(root_state.current_player),
                action_stats=(),
            )

        root_tactical_mask = (
            two_ply_tactical_action_mask(root_state)
            if self.config.force_two_ply_tactics
            else None
        )
        root = _Node(prior=1.0)
        self._evaluate_and_expand(root, root_state)
        if root_tactical_mask is not None:
            root.children = {
                action: child
                for action, child in root.children.items()
                if root_tactical_mask[action]
            }
        if add_root_noise:
            self._add_root_noise(root, rng or np.random.default_rng())

        for _ in range(self.config.num_simulations):
            node = root
            state = root_state
            search_path = [node]

            while node.is_expanded and node.children:
                action, node = self._select_child(node)
                state = play(
                    state,
                    action_to_move(action, state.board_size),
                )
                search_path.append(node)

            if state.is_terminal:
                leaf_value = state.outcome.value_for(state.current_player)
            else:
                leaf_value = self._evaluate_and_expand(node, state)

            self._backpropagate(search_path, leaf_value)

        return self._result(root, root_state.board_size)

    @staticmethod
    def _add_root_noise(
        root: _Node,
        rng: np.random.Generator,
        alpha: float = 0.3,
        fraction: float = 0.25,
    ) -> None:
        children = tuple(root.children.values())
        noise = rng.dirichlet(np.full(len(children), alpha, dtype=np.float64))
        for child, noise_value in zip(children, noise, strict=True):
            child.prior = (
                (1.0 - fraction) * child.prior
                + fraction * float(noise_value)
            )

    def _evaluate_and_expand(self, node: _Node, state: GameState) -> float:
        evaluation = self.evaluator.evaluate(state)
        legal_mask = legal_action_mask(state)
        if self.config.force_immediate_tactics:
            legal_mask &= tactical_action_mask(state)
        priors = _masked_policy(
            evaluation.policy_logits,
            legal_mask,
        )
        if self.config.uniform_prior_mix:
            legal_count = int(legal_mask.sum())
            priors[legal_mask] = (
                (1.0 - self.config.uniform_prior_mix) * priors[legal_mask]
                + self.config.uniform_prior_mix / legal_count
            )

        for action in np.flatnonzero(legal_mask):
            action_index = int(action)
            node.children[action_index] = _Node(
                prior=float(priors[action_index]),
            )

        node.is_expanded = True
        return float(evaluation.value)

    def _select_child(self, node: _Node) -> tuple[int, _Node]:
        best_action = -1
        best_child: _Node | None = None
        best_score = -float("inf")
        parent_scale = sqrt(node.visit_count + 1)

        for action, child in node.children.items():
            # child.mean_value is from the next player's perspective, so its
            # sign is reversed when the current player compares actions.
            q_value = -child.mean_value
            exploration = (
                self.config.c_puct
                * child.prior
                * parent_scale
                / (child.visit_count + 1)
            )
            score = q_value + exploration

            if score > best_score:
                best_action = action
                best_child = child
                best_score = score

        if best_child is None:
            raise RuntimeError("cannot select a child from an unexpanded node")
        return best_action, best_child

    @staticmethod
    def _backpropagate(search_path: list[_Node], leaf_value: float) -> None:
        value = leaf_value
        for node in reversed(search_path):
            node.visit_count += 1
            node.value_sum += value
            value = -value

    @staticmethod
    def _result(root: _Node, board_size: int) -> SearchResult:
        action_stats = tuple(
            ActionStats(
                action=action,
                move=action_to_move(action, board_size),
                prior=child.prior,
                visit_count=child.visit_count,
                q_value=-child.mean_value,
            )
            for action, child in root.children.items()
        )
        return SearchResult(
            board_size=board_size,
            root_value=root.mean_value,
            action_stats=action_stats,
        )


def _masked_policy(logits: np.ndarray, legal_mask: np.ndarray) -> np.ndarray:
    flat_logits = np.asarray(logits, dtype=np.float64).reshape(-1)
    flat_mask = np.asarray(legal_mask, dtype=np.bool_).reshape(-1)

    if flat_logits.shape != flat_mask.shape:
        raise ValueError(
            "policy logits must contain exactly one value for each board position"
        )

    legal_logits = flat_logits[flat_mask]
    if not np.isfinite(legal_logits).all():
        raise ValueError("policy logits for legal actions must be finite")

    shifted_logits = legal_logits - legal_logits.max()
    legal_probabilities = np.exp(shifted_logits)
    legal_probabilities /= legal_probabilities.sum()

    probabilities = np.zeros_like(flat_logits, dtype=np.float64)
    probabilities[flat_mask] = legal_probabilities
    return probabilities
