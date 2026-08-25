"""Lazy local model loading for browser-driven AI moves."""

import os
from pathlib import Path

from gomoku.game import GameState, Move
from gomoku.network import TorchEvaluator, select_device
from gomoku.search import MCTS, MCTSConfig, SearchResult
from gomoku.training.checkpoint import load_model

DEFAULT_MODEL_PATH = Path("runs/strength-v2/checkpoints/best.pt")


class AIService:
    def __init__(self) -> None:
        self.model_path = Path(
            os.environ.get("GOMOKU_MODEL_PATH", DEFAULT_MODEL_PATH)
        ).resolve()
        self.simulations = int(os.environ.get("GOMOKU_WEB_SIMULATIONS", "320"))
        self.uniform_prior_mix = float(
            os.environ.get("GOMOKU_WEB_UNIFORM_PRIOR_MIX", "0.25")
        )
        self.force_immediate_tactics = (
            os.environ.get("GOMOKU_WEB_FORCE_IMMEDIATE_TACTICS", "true").lower()
            == "true"
        )
        self.force_two_ply_tactics = (
            os.environ.get("GOMOKU_WEB_FORCE_TWO_PLY_TACTICS", "true").lower()
            == "true"
        )
        self._model_modified_at: float | None = None
        self._mcts: MCTS | None = None

    @property
    def is_available(self) -> bool:
        return self.model_path.exists()

    def select_move(self, state: GameState) -> tuple[Move, SearchResult]:
        self._reload_if_needed()
        if self._mcts is None:
            raise FileNotFoundError(f"model checkpoint not found: {self.model_path}")
        result = self._mcts.search(state)
        if result.best_move is None:
            raise RuntimeError("AI cannot move in a terminal game")
        return result.best_move, result

    def _reload_if_needed(self) -> None:
        if not self.model_path.exists():
            self._mcts = None
            self._model_modified_at = None
            return

        modified_at = self.model_path.stat().st_mtime
        if self._mcts is not None and modified_at == self._model_modified_at:
            return

        device = select_device("cpu")
        model, _ = load_model(self.model_path, device)
        self._mcts = MCTS(
            TorchEvaluator(model, device),
            MCTSConfig(
                num_simulations=self.simulations,
                uniform_prior_mix=self.uniform_prior_mix,
                force_immediate_tactics=self.force_immediate_tactics,
                force_two_ply_tactics=self.force_two_ply_tactics,
            ),
        )
        self._model_modified_at = modified_at
