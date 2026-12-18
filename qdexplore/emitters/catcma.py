"""pyribs EvolutionStrategyBase adapter for ``cmaes.CatCMA``.

Wraps mixed continuous + categorical CatCMA so it plugs into
:class:`~ribs.emitters.EvolutionStrategyEmitter` via ``es=CatCMAEvolutionStrategy``
and ``es_kwargs={"layout": layout}``.

Shared layout helpers are also used by :class:`~operators.CatCmaOperator`.

**``should_stop`` patch**: ``CatCMAEvolutionStrategy.tell`` feeds ``cmaes.CatCMA``
rank-position fitness (``0, 1, ..., batch_size-1``), not the ranker's real values
(see ``ranking_indices_to_minimization``) -- this preserves the ranking order,
which is all the algorithm's mean/covariance/categorical updates depend on, but
pins the best-ranked solution's fitness to exactly ``0.0`` every generation.
Stock ``cmaes.CatCMA.should_stop()`` includes a fitness-flatness ("funhist")
check that treats this as permanent stagnation and fires deterministically once
``generation > 10 + ceil(30 * n_continuous / population_size)`` -- restarting
every CatCMA emitter on a fixed schedule regardless of real search progress.
``PatchedCatCMA`` below overrides just that one method to drop the flatness
check while keeping the (fitness-independent) divergence and ill-conditioning
safety checks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from cmaes import CatCMA
from ribs.emitters.opt import EvolutionStrategyBase
from ribs.typing import Float, Int

if TYPE_CHECKING:
    from qdexplore.params import ParamSpace


@dataclass(frozen=True)
class ParamLayout:
    """Continuous/categorical layout of a flat solution vector."""

    n_params: int
    continuous_idx: np.ndarray
    discrete_idx: np.ndarray
    cat_values: tuple[np.ndarray, ...]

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
    def from_param_space(cls, space: ParamSpace) -> ParamLayout:
        return cls(
            n_params=space.n_params,
            continuous_idx=np.asarray(space.continuous_idx, dtype=int),
            discrete_idx=np.asarray(space.discrete_idx, dtype=int),
            cat_values=tuple(np.asarray(v, dtype=np.float64) for v in space.cat_values),
        )


def assemble_solution(
    x_cont: np.ndarray,
    c_onehot: np.ndarray,
    layout: ParamLayout,
    *,
    dtype: np.dtype = np.float64,
) -> np.ndarray:
    """Merge continuous sample and one-hot categoricals into a flat vector."""
    full = np.zeros(layout.n_params, dtype=dtype)
    if layout.n_continuous:
        full[layout.continuous_idx] = np.clip(x_cont, 0.0, 1.0)
    for j, didx in enumerate(layout.discrete_idx):
        k = int(np.argmax(c_onehot[j]))
        full[didx] = layout.cat_values[j][k]
    return full


def split_x0(x0: np.ndarray, layout: ParamLayout) -> tuple[np.ndarray, np.ndarray | None]:
    """Split a flat restart point into continuous mean and optional ``cat_param``."""
    x0 = np.asarray(x0, dtype=np.float64)
    if layout.n_continuous:
        x_mean = np.clip(x0[layout.continuous_idx], 0.0, 1.0)
    else:
        x_mean = np.empty(0, dtype=np.float64)

    if layout.n_categorical == 0:
        return x_mean, None

    kmax = int(layout.cat_num.max())
    cat_param = np.zeros((layout.n_categorical, kmax), dtype=np.float64)
    for j, didx in enumerate(layout.discrete_idx):
        k = int(np.argmin(np.abs(layout.cat_values[j] - x0[didx])))
        ki = int(layout.cat_num[j])
        cat_param[j, :ki] = 1.0 / ki
        cat_param[j, k] = max(0.5, 1.0 - (ki - 1) / ki)
        cat_param[j, :ki] /= cat_param[j, :ki].sum()
    return x_mean, cat_param


def ranking_to_minimization(ranking_values: np.ndarray) -> np.ndarray:
    """Map pyribs ranker values (higher is better) to CatCMA minimization fitness."""
    f = np.asarray(ranking_values, dtype=np.float64)
    finite = f[np.isfinite(f)]
    hi = float(finite.max()) if finite.size else 1.0
    lo = float(finite.min()) if finite.size else 0.0
    span = max(hi - lo, 1e-9)
    out = -f.copy()
    out[f == np.inf] = -(hi + 10.0 * span)
    out[~np.isfinite(f) & (f != np.inf)] = hi + 10.0 * span
    return out


def ranking_indices_to_minimization(
    ranking_indices: np.ndarray, batch_size: int
) -> np.ndarray:
    """Map ranker ordering to CatCMA fitness (lower is better).

    ``ranking_indices[0]`` is the best solution; CatCMA minimizes fitness.
    Preserves full two-stage ranker order (e.g. ``2imp``, ``2rd``, ``2obj``).
    """
    indices = np.asarray(ranking_indices, dtype=int)
    if indices.shape[0] != batch_size:
        raise ValueError(
            f"ranking_indices length {indices.shape[0]} != batch size {batch_size}"
        )
    fitness = np.empty(batch_size, dtype=np.float64)
    for rank_pos, idx in enumerate(indices):
        fitness[idx] = float(rank_pos)
    return fitness


def _continuous_bounds(
    layout: ParamLayout,
    lower_bounds: Float | np.ndarray,
    upper_bounds: Float | np.ndarray,
    dtype: np.dtype,
) -> np.ndarray | None:
    """Build CatCMA ``bounds`` array or ``None`` when continuous dims are unbounded."""
    if layout.n_continuous == 0:
        return None
    lo = np.asarray(lower_bounds, dtype=dtype)
    hi = np.asarray(upper_bounds, dtype=dtype)
    cont_lo = lo[layout.continuous_idx]
    cont_hi = hi[layout.continuous_idx]
    if np.all(np.isneginf(cont_lo)) and np.all(np.isposinf(cont_hi)):
        return None
    return np.stack([cont_lo, cont_hi], axis=1)


def _seed_int(seed) -> int | None:
    if seed is None:
        return None
    if isinstance(seed, np.random.SeedSequence):
        return int(seed.generate_state(1, dtype=np.uint32)[0])
    return int(seed) % (1 << 31)


class _CatCMANoFlatnessStop:
    """Mixin: ``should_stop()`` without the fitness-flatness (funhist) check.

    ``CatCMAEvolutionStrategy.tell`` feeds ``cmaes.CatCMA`` rank-position
    fitness (0..batch_size-1), not the ranker's real values -- this preserves
    ranking order (all that matters for the algorithm's mean/covariance/
    categorical updates) but pins the best-ranked fitness to exactly 0.0 every
    generation. The stock ``should_stop`` funhist check ("has the best fitness
    been flat for ~funhist_term generations?") is therefore a false positive
    that fires on a fixed schedule, unrelated to real search progress. The
    divergence and ill-conditioning checks are untouched -- they read internal
    optimizer state (sigma, covariance eigenvalues), not fitness, so they
    remain valid restart signals.
    """

    def should_stop(self) -> bool:
        B, D = self._eigen_decomposition()

        # Stop if detecting divergent behavior.
        if self._sigma * np.max(D) > self._tolxup:
            return True

        # Stop if the condition number of the covariance matrix exceeds the
        # configured threshold.
        condition_cov = np.max(D) / np.min(D)
        if condition_cov > self._tolconditioncov:
            return True

        return False


class PatchedCatCMA(_CatCMANoFlatnessStop, CatCMA):
    """``cmaes.CatCMA`` with the fitness-flatness stop check removed.

    All sampling/adaptation (``ask``, ``tell``, eigen-decomposition, ASNG
    categorical update, margin correction) is inherited unmodified from the
    pinned ``cmaes`` package -- only ``should_stop`` is overridden. See the
    module docstring for why.
    """


class CatCMAEvolutionStrategy(EvolutionStrategyBase):
    """Evolution strategy optimizer wrapping ``cmaes.CatCMA`` for pyribs emitters.

    Uses :class:`PatchedCatCMA` rather than ``cmaes.CatCMA`` directly -- see the
    module docstring for why the stock ``should_stop`` fitness-flatness check
    must be disabled given this class's rank-position ``tell`` fitness.
    """

    def __init__(
        self,
        sigma0: Float,
        solution_dim: Int,
        batch_size: Int | None = None,
        seed: Int | None = None,
        dtype=np.float64,
        lower_bounds: Float | np.ndarray = -np.inf,
        upper_bounds: Float | np.ndarray = np.inf,
        *,
        layout: ParamLayout,
    ) -> None:
        if layout.n_params != solution_dim:
            raise ValueError(
                f"layout.n_params ({layout.n_params}) must match solution_dim ({solution_dim})"
            )
        if layout.n_continuous < 2:
            raise ValueError(
                "CatCMA requires at least 2 continuous dimensions (cmaes.CatCMA constraint)"
            )
        if layout.n_categorical < 1:
            raise ValueError(
                "CatCMA requires at least 1 categorical dimension (cmaes.CatCMA constraint)"
            )

        self._CatCMA = PatchedCatCMA
        self.layout = layout
        self.sigma0 = float(sigma0)
        self.solution_dim = int(solution_dim)
        self.dtype = np.dtype(dtype)
        self.batch_size = (
            4 + int(3 * np.log(max(solution_dim, 2)))
            if batch_size is None
            else int(batch_size)
        )
        self._seed = _seed_int(seed)
        self._cont_bounds = _continuous_bounds(layout, lower_bounds, upper_bounds, self.dtype)
        self._opt = None
        self._batch_pairs: list[tuple[np.ndarray, np.ndarray]] = []
        self.reset(np.zeros(solution_dim, dtype=self.dtype))

    def _new_optimizer(
        self,
        x_mean: np.ndarray,
        *,
        cat_param: np.ndarray | None = None,
        seed: int | None = None,
    ):
        kwargs = dict(
            mean=x_mean.astype(np.float64),
            sigma=self.sigma0,
            cat_num=self.layout.cat_num,
            population_size=self.batch_size,
            seed=(seed if seed is not None else self._seed),
        )
        if self._cont_bounds is not None:
            kwargs["bounds"] = self._cont_bounds
        if cat_param is not None:
            kwargs["cat_param"] = cat_param
        return self._CatCMA(**kwargs)

    def reset(self, x0: np.ndarray) -> None:
        x_mean, cat_param = split_x0(x0, self.layout)
        self._opt = self._new_optimizer(x_mean, cat_param=cat_param, seed=self._seed)
        self._batch_pairs = []

    def ask(self, batch_size: Int | None = None) -> np.ndarray:
        if batch_size is None:
            batch_size = self.batch_size
        batch_size = int(batch_size)

        pairs: list[tuple[np.ndarray, np.ndarray]] = []
        rows = np.empty((batch_size, self.solution_dim), dtype=self.dtype)
        for i in range(batch_size):
            x, c = self._opt.ask()
            pairs.append((x, c))
            rows[i] = assemble_solution(x, c, self.layout, dtype=self.dtype)
        self._batch_pairs = pairs
        return rows

    def tell(
        self,
        ranking_indices: np.ndarray,
        ranking_values: np.ndarray,
        num_parents: Int,
    ) -> None:
        if num_parents == 0 or not self._batch_pairs:
            return

        batch_size = len(self._batch_pairs)
        fitness = ranking_indices_to_minimization(ranking_indices, batch_size)

        self._opt.tell(
            [(self._batch_pairs[i], float(fitness[i])) for i in range(batch_size)]
        )

    def check_stop(self, ranking_values: np.ndarray) -> bool:
        return bool(self._opt.should_stop())
