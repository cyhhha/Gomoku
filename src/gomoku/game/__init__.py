"""棋盘状态与游戏规则。"""

from gomoku.game.rules import is_legal, legal_moves, new_game, play
from gomoku.game.state import GameState
from gomoku.game.types import GameOutcome, IllegalMoveError, Move, Player

__all__ = [
    "GameOutcome",
    "GameState",
    "IllegalMoveError",
    "Move",
    "Player",
    "is_legal",
    "legal_moves",
    "new_game",
    "play",
]
