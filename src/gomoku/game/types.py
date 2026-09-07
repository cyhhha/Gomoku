"""规则引擎共用的小型领域类型。"""

from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import Self


class Player(IntEnum):
    """两名棋手及其在棋盘上的取值。"""

    BLACK = 1
    WHITE = -1

    @property
    def opponent(self) -> Self:
        return type(self)(-self.value)


@dataclass(frozen=True, slots=True)
class Move:
    """从零开始计数的棋盘坐标。"""

    row: int
    column: int


class GameOutcome(Enum):
    """游戏状态中记录的对局结果。"""

    ONGOING = "ongoing"
    BLACK_WIN = "black_win"
    WHITE_WIN = "white_win"
    DRAW = "draw"

    @property
    def winner(self) -> Player | None:
        if self is GameOutcome.BLACK_WIN:
            return Player.BLACK
        if self is GameOutcome.WHITE_WIN:
            return Player.WHITE
        return None

    def value_for(self, player: Player) -> float:
        """返回从指定棋手视角观察的终局结果。"""

        if self is GameOutcome.ONGOING:
            raise ValueError("an ongoing game has no terminal value")
        if self is GameOutcome.DRAW:
            return 0.0
        return 1.0 if self.winner is player else -1.0


class IllegalMoveError(ValueError):
    """当某一步无法在给定状态中落下时抛出。"""
