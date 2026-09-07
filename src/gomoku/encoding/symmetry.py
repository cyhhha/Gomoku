"""用于数据增强的八种方形棋盘对称变换。"""

from enum import IntEnum

import numpy as np
from numpy.typing import NDArray

from gomoku.encoding.features import Features

Policy = NDArray[np.float32]


class Symmetry(IntEnum):
    """四种旋转方式，分别在预先进行和不进行左右镜像时应用。"""

    IDENTITY = 0
    ROTATE_90 = 1
    ROTATE_180 = 2
    ROTATE_270 = 3
    MIRROR = 4
    MIRROR_ROTATE_90 = 5
    MIRROR_ROTATE_180 = 6
    MIRROR_ROTATE_270 = 7


def transform_features(features: Features, symmetry: Symmetry) -> Features:
    """对所有空间特征平面应用一种对称变换。"""

    return _transform_spatial(features, symmetry)


def transform_policy(
    policy: Policy,
    board_size: int,
    symmetry: Symmetry,
) -> Policy:
    """使策略概率随对应的棋盘位置一起变换。"""

    policy_board = policy.reshape(board_size, board_size)
    transformed = _transform_spatial(policy_board, symmetry)
    return transformed.reshape(-1)


def augment_sample(
    features: Features,
    policy: Policy,
) -> list[tuple[Features, Policy]]:
    """为一个训练样本生成八种等价朝向。"""

    board_size = int(features.shape[-1])
    return [
        (
            transform_features(features, symmetry),
            transform_policy(policy, board_size, symmetry),
        )
        for symmetry in Symmetry
    ]


def _transform_spatial(
    values: NDArray[np.generic],
    symmetry: Symmetry,
) -> NDArray:
    transformed = values
    symmetry_index = int(symmetry)

    if symmetry_index >= 4:
        transformed = np.flip(transformed, axis=-1)

    transformed = np.rot90(
        transformed,
        k=symmetry_index % 4,
        axes=(-2, -1),
    )

    # NumPy 的旋转和翻转可能产生负步长，而 PyTorch 无法通过
    # torch.from_numpy 直接处理这种数组。
    return np.ascontiguousarray(transformed)
