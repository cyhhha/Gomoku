"""用于约束搜索扩展的小型精确战术规则。"""

from functools import lru_cache

import numpy as np

from gomoku.game import GameState, Player


def immediate_winning_action_mask(
    state: GameState,
    player: Player,
) -> np.ndarray:
    """返回 ``player`` 一步即可获胜的空位。"""

    if state.is_terminal:
        return np.zeros(state.board.size, dtype=np.bool_)

    windows = _line_windows(state.board_size, state.win_length)
    values = state.board.reshape(-1)[windows]
    winning, _ = _player_patterns(values, windows, state.board.size, player)
    return winning


def tactical_action_mask(state: GameState) -> np.ndarray:
    """优先立即取胜，否则必须阻挡对手立即获胜。"""

    if state.is_terminal:
        return np.zeros(state.board.size, dtype=np.bool_)

    windows = _line_windows(state.board_size, state.win_length)
    values = state.board.reshape(-1)[windows]
    winning, _ = _player_patterns(
        values,
        windows,
        state.board.size,
        state.current_player,
    )
    if winning.any():
        return winning

    blocking, _ = _player_patterns(
        values,
        windows,
        state.board.size,
        state.current_player.opponent,
    )
    if blocking.any():
        return blocking

    return np.asarray(state.board == 0, dtype=np.bool_).reshape(-1)


def two_ply_tactical_action_mask(state: GameState) -> np.ndarray:
    """在立即取胜与防守约束之外，加入精确的一步双杀判断。"""

    if state.is_terminal:
        return np.zeros(state.board.size, dtype=np.bool_)

    windows = _line_windows(state.board_size, state.win_length)
    values = state.board.reshape(-1)[windows]
    winning, own_partners = _player_patterns(
        values,
        windows,
        state.board.size,
        state.current_player,
    )
    if winning.any():
        return winning

    blocking, opponent_partners = _player_patterns(
        values,
        windows,
        state.board.size,
        state.current_player.opponent,
    )
    if blocking.any():
        return blocking

    forcing = _fork_mask(state, winning, own_partners, blocking)
    if forcing.any():
        return forcing

    fork_blocks = _fork_mask(state, blocking, opponent_partners, winning)
    if fork_blocks.any():
        return fork_blocks

    return np.asarray(state.board == 0, dtype=np.bool_).reshape(-1)


def fork_creating_action_mask(
    state: GameState,
    player: Player,
) -> np.ndarray:
    """返回能够安全制造至少两个立即获胜点的落子。"""

    if state.is_terminal:
        return np.zeros(state.board.size, dtype=np.bool_)

    windows = _line_windows(state.board_size, state.win_length)
    values = state.board.reshape(-1)[windows]
    winning, partners = _player_patterns(
        values,
        windows,
        state.board.size,
        player,
    )
    opponent_winning, _ = _player_patterns(
        values,
        windows,
        state.board.size,
        player.opponent,
    )
    return _fork_mask(state, winning, partners, opponent_winning)


def _fork_mask(
    state: GameState,
    existing_wins: np.ndarray,
    partners: list[set[int]],
    opponent_wins: np.ndarray,
) -> np.ndarray:
    """由一次线段扫描的结果合成安全双杀落子。"""

    forcing = np.zeros(state.board.size, dtype=np.bool_)
    opponent_win_count = int(opponent_wins.sum())
    existing_win_actions = set(map(int, np.flatnonzero(existing_wins)))

    for action in np.flatnonzero(state.board.reshape(-1) == 0):
        action_index = int(action)

        # 直接获胜后已经终局，不属于“制造下一回合双杀”。
        if existing_wins[action_index]:
            continue

        # 落子只能消除该位置上的一个对手一步胜点；若仍有胜点则不安全。
        remaining_opponent_wins = (
            opponent_win_count - int(opponent_wins[action_index])
        )
        if remaining_opponent_wins:
            continue

        future_wins = existing_win_actions | partners[action_index]
        if len(future_wins) >= 2:
            forcing[action_index] = True

    return forcing


def _player_patterns(
    values: np.ndarray,
    windows: np.ndarray,
    board_area: int,
    player: Player,
) -> tuple[np.ndarray, list[set[int]]]:
    """找出一步胜点，以及落一子后会形成的一步胜点关系。"""

    winning = np.zeros(board_area, dtype=np.bool_)
    partners = [set() for _ in range(board_area)]
    if not len(windows):
        return winning, partners

    open_windows = np.all(values != player.opponent.value, axis=1)
    empty_counts = np.count_nonzero(values == 0, axis=1)

    for window_index in np.flatnonzero(open_windows & (empty_counts == 1)):
        window = windows[int(window_index)]
        window_values = values[int(window_index)]
        winning[int(window[window_values == 0][0])] = True

    for window_index in np.flatnonzero(open_windows & (empty_counts == 2)):
        window = windows[int(window_index)]
        window_values = values[int(window_index)]
        first, second = map(int, window[window_values == 0])
        partners[first].add(second)
        partners[second].add(first)

    return winning, partners


@lru_cache(maxsize=None)
def _line_windows(board_size: int, win_length: int) -> np.ndarray:
    """缓存棋盘上全部连续获胜线段；固定连子数时数量为 O(棋盘面积)。"""

    if win_length <= 0:
        raise ValueError("win_length must be positive")
    if win_length > board_size:
        return np.empty((0, win_length), dtype=np.int32)

    windows: list[tuple[int, ...]] = []
    last_start = board_size - win_length + 1

    for row in range(board_size):
        for column in range(last_start):
            windows.append(
                tuple(row * board_size + column + offset for offset in range(win_length))
            )
    for column in range(board_size):
        for row in range(last_start):
            windows.append(
                tuple((row + offset) * board_size + column for offset in range(win_length))
            )
    for row in range(last_start):
        for column in range(last_start):
            windows.append(
                tuple(
                    (row + offset) * board_size + column + offset
                    for offset in range(win_length)
                )
            )
            windows.append(
                tuple(
                    (row + offset) * board_size + column + win_length - 1 - offset
                    for offset in range(win_length)
                )
            )

    result = np.asarray(windows, dtype=np.int32)
    result.setflags(write=False)
    return result
