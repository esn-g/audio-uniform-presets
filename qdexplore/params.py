"""Search-space description for the synth parameter vector.

* ``ParamPostprocessor``: clip continuous params, snap discrete ones to valid values.
* ``ParamSpace``: continuous / categorical layout (used by catCMA and the baselines).
* Uniform sampling + mutation helpers for the ``random`` / ``uniform`` emitters.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qdexplore.synth import PresetHelper


class ParamPostprocessor:
    """Clip continuous params to their interval and snap discrete params to the
    nearest valid value. Operates on a single ``(n_params,)`` vector or a batch."""

    def __init__(self, preset_helper: PresetHelper):
        self.n_params = preset_helper.num_used_parameters
        continuous_idx, continuous_lo, continuous_hi = [], [], []
        discrete_idx, discrete_values = [], []

        for i, p in enumerate(preset_helper.used_parameters):
            if p.type == "num" and p.cardinality == -1:
                continuous_idx.append(i)
                continuous_lo.append(p.interval[0])
                continuous_hi.append(p.interval[1])
            else:
                discrete_idx.append(i)
                discrete_values.append(np.asarray(p.cat_values, dtype=np.float64))

        self.continuous_idx = np.asarray(continuous_idx, dtype=int)
        self.continuous_lo = np.asarray(continuous_lo)
        self.continuous_hi = np.asarray(continuous_hi)
        self.discrete_idx = np.asarray(discrete_idx, dtype=int)
        self.discrete_values = discrete_values

    def __call__(self, raw_params: np.ndarray) -> np.ndarray:
        out = np.clip(raw_params, 0.0, 1.0)
        if out.ndim == 1:
            out = out[np.newaxis, :]

        if len(self.continuous_idx):
            out[:, self.continuous_idx] = np.clip(
                out[:, self.continuous_idx], self.continuous_lo, self.continuous_hi
            )
        for idx, values in zip(self.discrete_idx, self.discrete_values):
            col = out[:, idx]
            nearest = np.argmin(np.abs(col[:, None] - values[None, :]), axis=1)
            out[:, idx] = values[nearest]

        return out.squeeze(axis=0) if raw_params.ndim == 1 else out


@dataclass
class ParamSpace:
    """Continuous/categorical layout of the used parameters, for catCMA.

    ``continuous_idx`` and ``discrete_idx`` are positions into the full
    ``n_params`` vector. ``cat_values[j]`` lists the valid values of the j-th
    discrete parameter (``discrete_idx[j]``); ``cat_num[j]`` is its cardinality.

    ``discrete_ordered[j]`` controls mutation: adjacent index step vs uniform
    random other value (see ``mutate_discrete``).
    """

    n_params: int
    continuous_idx: np.ndarray
    discrete_idx: np.ndarray
    cat_values: list[np.ndarray]
    continuous_lo: np.ndarray = None  # type: ignore[assignment]
    continuous_hi: np.ndarray = None  # type: ignore[assignment]
    discrete_ordered: list[bool] | None = None

    def __post_init__(self) -> None:
        if self.continuous_lo is None:
            self.continuous_lo = np.zeros(0, dtype=np.float64)
        if self.continuous_hi is None:
            self.continuous_hi = np.zeros(0, dtype=np.float64)
        if self.discrete_ordered is None:
            self.discrete_ordered = [True] * len(self.cat_values)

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
        continuous_idx, continuous_lo, continuous_hi = [], [], []
        discrete_idx, cat_values, discrete_ordered = [], [], []
        for i, p in enumerate(preset_helper.used_parameters):
            if p.type == "num" and p.cardinality == -1:
                continuous_idx.append(i)
                continuous_lo.append(p.interval[0])
                continuous_hi.append(p.interval[1])
            else:
                discrete_idx.append(i)
                cat_values.append(np.asarray(p.cat_values, dtype=np.float64))
                if p.type == "cat":
                    discrete_ordered.append(False)
                else:
                    discrete_ordered.append(True)
        return cls(
            n_params=preset_helper.num_used_parameters,
            continuous_idx=np.asarray(continuous_idx, dtype=int),
            discrete_idx=np.asarray(discrete_idx, dtype=int),
            cat_values=cat_values,
            continuous_lo=np.asarray(continuous_lo, dtype=np.float64),
            continuous_hi=np.asarray(continuous_hi, dtype=np.float64),
            discrete_ordered=discrete_ordered,
        )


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
    """Add Gaussian noise to continuous params and clip to each interval."""
    if sigma <= 0 or space.n_continuous == 0:
        return
    cols = space.continuous_idx
    noise = rng.normal(0.0, sigma, size=(x.shape[0], cols.size))
    x[:, cols] = np.clip(
        x[:, cols] + noise,
        space.continuous_lo,
        space.continuous_hi,
    )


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
