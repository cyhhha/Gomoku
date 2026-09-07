"""单局本地游戏的内存状态。"""

from gomoku.game import GameState, Move, new_game, play


class GameSession:
    """跟踪浏览器中当前显示的棋局。"""

    def __init__(self) -> None:
        self.state = new_game()

    def play_move(self, move: Move) -> GameState:
        self.state = play(self.state, move)
        return self.state

    def reset(self) -> GameState:
        self.state = new_game()
        return self.state
