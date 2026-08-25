"""In-memory state for one local game."""

from gomoku.game import GameState, Move, new_game, play


class GameSession:
    """Keep track of the game currently shown in the browser."""

    def __init__(self) -> None:
        self.state = new_game()

    def play_move(self, move: Move) -> GameState:
        self.state = play(self.state, move)
        return self.state

    def reset(self) -> GameState:
        self.state = new_game()
        return self.state

