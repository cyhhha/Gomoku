"""In-memory replay sampling and compact self-play shards."""

from collections import deque
from pathlib import Path

import numpy as np

from gomoku.encoding import Symmetry, transform_features, transform_policy
from gomoku.selfplay import TrainingSample


class ReplayBuffer:
    def __init__(self, capacity: int) -> None:
        self._samples: deque[TrainingSample] = deque(maxlen=capacity)

    def __len__(self) -> int:
        return len(self._samples)

    def extend(self, samples: tuple[TrainingSample, ...] | list[TrainingSample]) -> None:
        self._samples.extend(samples)

    def sample_batch(
        self,
        batch_size: int,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        indices = rng.integers(0, len(self._samples), size=batch_size)
        features: list[np.ndarray] = []
        policies: list[np.ndarray] = []
        values = np.empty(batch_size, dtype=np.float32)

        for output_index, sample_index in enumerate(indices):
            sample = self._samples[int(sample_index)]
            symmetry = Symmetry(int(rng.integers(0, len(Symmetry))))
            features.append(transform_features(sample.features, symmetry))
            policies.append(
                transform_policy(
                    sample.policy,
                    sample.features.shape[-1],
                    symmetry,
                )
            )
            values[output_index] = sample.value

        return np.stack(features), np.stack(policies), values


def save_samples(path: Path, samples: tuple[TrainingSample, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        features=np.stack([sample.features for sample in samples]),
        policies=np.stack([sample.policy for sample in samples]),
        values=np.asarray([sample.value for sample in samples], dtype=np.float32),
    )


def load_samples(path: Path) -> tuple[TrainingSample, ...]:
    with np.load(path) as data:
        return tuple(
            TrainingSample(features, policy, float(value))
            for features, policy, value in zip(
                data["features"],
                data["policies"],
                data["values"],
                strict=True,
            )
        )
