"""Search-space description for the synth parameter vector.

* ``ParamSpace``: continuous / categorical layout (used by catCMA and the baselines).
* Uniform sampling + mutation helpers for the ``random`` / ``uniform`` emitters.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qdexplore.synth import PresetHelper


@dataclass
class ParamSpace:
    """Continuous/categorical layout of the used parameters, for catCMA.

    ``continuous_idx`` and ``discrete_idx`` are positions into the full
    ``n_params`` vector. ``cat_values[j]`` lists the valid values of the j-th
    discrete parameter (``discrete_idx[j]``); ``cat_num[j]`` is its cardinality.

    ``discrete_ordered[j]`` controls mutation: adjacent index step vs uniform
    random other value (see ``mutate_discrete``).

    ``restricted[j]`` marks discrete parameters with excluded categories (LFO
    sample & hold), which ``remove_excluded_categories`` enforces.
    """

    n_params: int
    continuous_idx: np.ndarray
    discrete_idx: np.ndarray
    cat_values: list[np.ndarray]
    discrete_ordered: list[bool] | None = None
    restricted: list[bool] | None = None

    def __post_init__(self) -> None:
        if self.discrete_ordered is None:
            self.discrete_ordered = [True] * len(self.cat_values)
        if self.restricted is None:
            self.restricted = [False] * len(self.cat_values)

    @property
    def n_continuous(self) -> int:
        return int(self.continuous_idx.size)

    @property
    def n_categorical(self) -> int:
        return int(self.discrete_idx.size)

    @property
    def cat_num(self) -> np.ndarray:
        return np.asarray([len(v) for v in self.cat_values], dtype=np.int64)

    @classmethod
    def from_preset_helper(cls, preset_helper: PresetHelper) -> "ParamSpace":
        continuous_idx = []
        discrete_idx, cat_values, discrete_ordered, restricted = [], [], [], []
        for i, p in enumerate(preset_helper.used_parameters):
            if p.type == "num" and p.cardinality == -1:
                continuous_idx.append(i)
            else:
                discrete_idx.append(i)
                cat_values.append(np.asarray(p.cat_values, dtype=np.float64))
                restricted.append(bool(p.excluded_cat_idx))
                if p.type == "cat":
                    discrete_ordered.append(False)
                else:
                    discrete_ordered.append(True)
        return cls(
            n_params=preset_helper.num_used_parameters,
            continuous_idx=np.asarray(continuous_idx, dtype=int),
            discrete_idx=np.asarray(discrete_idx, dtype=int),
            cat_values=cat_values,
            discrete_ordered=discrete_ordered,
            restricted=restricted,
        )


def remove_excluded_categories(x: np.ndarray, space: ParamSpace) -> None:
    """Snap params with excluded categories (LFO sample & hold) to the nearest allowed
    value, in-place. All other params are left untouched."""
    for idx, values, restricted in zip(space.discrete_idx, space.cat_values, space.restricted):
        if restricted:
            x[:, idx] = values[np.abs(x[:, idx, None] - values).argmin(axis=1)]


def sample_uniform_solutions(
    space: ParamSpace,
    rng: np.random.Generator,
    batch_size: int,
) -> np.ndarray:
    """Uniform i.i.d. samples over continuous dims and discrete ``cat_values``."""
    x = rng.uniform(0.0, 1.0, size=(batch_size, space.n_params))
    for j, idx in enumerate(space.discrete_idx):
        x[:, idx] = rng.choice(space.cat_values[j], size=batch_size)
    return x


def mutate_continuous(
    x: np.ndarray,
    space: ParamSpace,
    rng: np.random.Generator,
    sigma: float,
) -> None:
    """Add Gaussian noise to continuous params and clip to [0, 1]."""
    if sigma <= 0 or space.n_continuous == 0:
        return
    cols = space.continuous_idx
    noise = rng.normal(0.0, sigma, size=(x.shape[0], cols.size))
    x[:, cols] = np.clip(x[:, cols] + noise, 0.0, 1.0)


def mutate_discrete(
    x: np.ndarray,
    space: ParamSpace,
    rng: np.random.Generator,
    prob: float,
) -> None:
    """Mutate discrete params in-place with probability ``prob`` per param per row."""
    if prob <= 0 or space.n_categorical == 0:
        return
    batch_size = x.shape[0]
    for j, idx in enumerate(space.discrete_idx):
        mask = rng.random(batch_size) < prob
        if not np.any(mask):
            continue
        values = space.cat_values[j]
        n_val = len(values)
        parent_vals = x[mask, idx]
        parent_k = np.argmin(
            np.abs(parent_vals[:, None] - values[None, :]), axis=1
        )
        if space.discrete_ordered[j]:
            if n_val <= 1:
                new_k = parent_k
            else:
                new_k = parent_k.copy()
                for r in range(int(mask.sum())):
                    pk = int(parent_k[r])
                    if pk == 0:
                        new_k[r] = 1
                    elif pk == n_val - 1:
                        new_k[r] = pk - 1
                    else:
                        new_k[r] = pk + int(rng.choice([-1, 1]))
        else:
            if n_val <= 1:
                new_k = parent_k
            else:
                n_mut = int(mask.sum())
                new_k = parent_k.copy()
                for row in range(n_mut):
                    choices = np.delete(np.arange(n_val), parent_k[row])
                    new_k[row] = rng.choice(choices)
        x[mask, idx] = values[new_k]
