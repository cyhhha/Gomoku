"""The eight square-board symmetries used for data augmentation."""

from enum import IntEnum

import numpy as np
from numpy.typing import NDArray

from gomoku.encoding.features import Features

Policy = NDArray[np.float32]


class Symmetry(IntEnum):
    """Four rotations, with and without a left-right mirror first."""

    IDENTITY = 0
    ROTATE_90 = 1
    ROTATE_180 = 2
    ROTATE_270 = 3
    MIRROR = 4
    MIRROR_ROTATE_90 = 5
    MIRROR_ROTATE_180 = 6
    MIRROR_ROTATE_270 = 7


def transform_features(features: Features, symmetry: Symmetry) -> Features:
    """Apply one symmetry to every spatial feature plane."""

    return _transform_spatial(features, symmetry)


def transform_policy(
    policy: Policy,
    board_size: int,
    symmetry: Symmetry,
) -> Policy:
    """Move policy probabilities together with their board positions."""

    policy_board = policy.reshape(board_size, board_size)
    transformed = _transform_spatial(policy_board, symmetry)
    return transformed.reshape(-1)


def augment_sample(
    features: Features,
    policy: Policy,
) -> list[tuple[Features, Policy]]:
    """Create all eight equivalent orientations of one training sample."""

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

    # NumPy rotations and flips may produce negative strides, which PyTorch
    # cannot consume directly with torch.from_numpy.
    return np.ascontiguousarray(transformed)
