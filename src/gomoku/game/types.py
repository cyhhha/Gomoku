"""Small domain types shared by the rule engine."""

from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import Self


class Player(IntEnum):
    """The two players and their values on the board."""

    BLACK = 1
    WHITE = -1

    @property
    def opponent(self) -> Self:
        return type(self)(-self.value)


@dataclass(frozen=True, slots=True)
class Move:
    """A zero-based board coordinate."""

    row: int
    column: int


class GameOutcome(Enum):
    """The result recorded on a game state."""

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
        """Return the terminal result from one player's perspective."""

        if self is GameOutcome.ONGOING:
            raise ValueError("an ongoing game has no terminal value")
        if self is GameOutcome.DRAW:
            return 0.0
        return 1.0 if self.winner is player else -1.0


class IllegalMoveError(ValueError):
    """Raised when a move cannot be played on the given state."""

