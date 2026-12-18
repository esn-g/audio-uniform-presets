"""Emitters for ``qd_explore.py`` (pyribs ``Scheduler`` compatible).

``make_emitters`` returns ``n_emitters`` independent emitters that plug into a
:class:`ribs.schedulers.Scheduler`:

  * ``cma``    — stock :class:`ribs.emitters.EvolutionStrategyEmitter` with
                 ``es="cma_es"`` (Fontaine-style CMA-ME/CMA-MAE, arXiv:1912.02400).
  * ``catcma`` — the same emitter with ``es=CatCMAEvolutionStrategy``
                 (``ribs_cat_cma.py``): continuous params form the Gaussian,
                 discrete params are native categoricals. The emitter's full
                 ranker ordering is preserved via rank-position fitness.
  * ``random`` — synth-aware mutation baseline: Gaussian noise on continuous
                 params, Bernoulli discrete jumps (adjacent vs random). No-op
                 ``tell``.
  * ``uniform``— brute-force control: uniform i.i.d. sampling of the parameter
                 space every iteration (categorical-aware). No-op ``tell``.

Ranking (``ranker``), parent selection (``selection_rule``) and restarts
(``restart_rule``) are handled inside ``EvolutionStrategyEmitter``; both ES
types default to ``selection_rule="mu"`` (CatCMA cannot honor "filter") and
``restart_rule="no_improvement"``.
"""

from __future__ import annotations

import numpy as np

from ribs.archives import ArchiveBase
from ribs.emitters import EmitterBase, EvolutionStrategyEmitter

from core_render import (
    ParamSpace,
    mutate_continuous,
    mutate_discrete,
    sample_uniform_solutions,
)
from ribs_cat_cma import CatCMAEvolutionStrategy, ParamLayout


# ===================================================================
# Baseline emitters (no adaptation)
# ===================================================================

class RandomEmitter(EmitterBase):
    """Mutate elites sampled from the store: continuous Gaussian + discrete jumps.

    Continuous parameters (true ``num`` with ``cardinality==-1``) receive
    zero-mean Gaussian noise clipped to each parameter interval. Each discrete
    parameter is mutated independently with probability ``cat_mutation_prob``:
    adjacent index step for ordered discretes, uniform other value for
    unordered categoricals. Cold start uses categorical-aware uniform sampling.
    """

    def __init__(
        self,
        archive: ArchiveBase,
        *,
        store_archive: ArchiveBase,
        space: ParamSpace,
        batch_size: int,
        mutation_sigma: float,
        cat_mutation_prob: float = 0.2,
        seed: int | None = None,
    ) -> None:
        super().__init__(
            archive,
            solution_dim=store_archive.solution_dim,
            bounds=None,
            lower_bounds=None,
            upper_bounds=None,
        )
        self._store = store_archive
        self._space = space
        self._batch_size = int(batch_size)
        self._mutation_sigma = float(mutation_sigma)
        self._cat_mutation_prob = float(cat_mutation_prob)
        self._rng = np.random.default_rng(seed)

    @property
    def batch_size(self) -> int:
        return self._batch_size

    def ask(self) -> np.ndarray:
        if len(self._store) == 0:
            return sample_uniform_solutions(
                self._space, self._rng, self._batch_size,
            )
        out = np.asarray(
            self._store.sample_elites(self._batch_size)["solution"], dtype=np.float64
        ).copy()
        mutate_continuous(out, self._space, self._rng, self._mutation_sigma)
        mutate_discrete(out, self._space, self._rng, self._cat_mutation_prob)
        return out

    def tell(self, solution, objective, measures, add_info, **fields) -> None:
        return None


class UniformEmitter(EmitterBase):
    """Feedback-free control: uniform i.i.d. sampling of the parameter space.

    Continuous params are drawn from ``[0, 1]``; each discrete param is drawn
    uniformly over its ``cat_values`` (categorical-aware, matching how catCMA
    treats discretes), so the ``ParamPostprocessor`` snap is a no-op there.
    """

    def __init__(
        self,
        archive: ArchiveBase,
        *,
        space: ParamSpace,
        batch_size: int,
        seed: int | None = None,
    ) -> None:
        super().__init__(
            archive,
            solution_dim=space.n_params,
            bounds=None,
            lower_bounds=None,
            upper_bounds=None,
        )
        self._space = space
        self._batch_size = int(batch_size)
        self._rng = np.random.default_rng(seed)

    @property
    def batch_size(self) -> int:
        return self._batch_size

    def ask(self) -> np.ndarray:
        x = self._rng.uniform(0.0, 1.0, size=(self._batch_size, self._space.n_params))
        for j, idx in enumerate(self._space.discrete_idx):
            x[:, idx] = self._rng.choice(self._space.cat_values[j], size=self._batch_size)
        return x

    def tell(self, solution, objective, measures, add_info, **fields) -> None:
        return None


# ===================================================================
# Factory
# ===================================================================

def _x0(rng: np.random.Generator, x0_pool: np.ndarray | None, dim: int) -> np.ndarray:
    """Initial ES mean: a random start-archive preset if seeded, else uniform."""
    if x0_pool is not None and len(x0_pool) > 0:
        return np.asarray(x0_pool[rng.integers(len(x0_pool))], dtype=np.float64)
    return rng.uniform(0.1, 0.9, size=dim)


def make_emitters(
    operator: str,
    *,
    archive: ArchiveBase,
    store_archive: ArchiveBase,
    space: ParamSpace,
    n_emitters: int,
    batch_size: int,
    sigma0: float,
    mutation_sigma: float,
    cat_mutation_prob: float = 0.2,
    ranker: str,
    selection_rule: str = "mu",
    restart_rule: str = "no_improvement",
    bounded: bool = False,
    x0_pool: np.ndarray | None = None,
    seed: int = 42,
) -> list[EmitterBase]:
    """Build ``n_emitters`` emitters of the requested type.

    Args:
        archive: Ranking archive (proximity / CVT / density) the ES emitters
            rank against and restart from.
        store_archive: Elite-storing archive (used by ``random`` for parents;
            same object as ``archive`` except in dds mode).
        x0_pool: Optional (N, dim) solutions (start-archive presets) to draw
            initial ES means from; uniform(0.1, 0.9) otherwise.
    """
    operator = operator.lower()
    rng = np.random.default_rng(seed)
    dim = space.n_params

    if operator in ("cma", "catcma"):
        if bounded:
            lower_bounds = np.zeros(dim)
            upper_bounds = np.ones(dim)
        else:
            lower_bounds = upper_bounds = None

        es_args: dict = {"es": "cma_es", "es_kwargs": None}
        if operator == "catcma":
            es_args = {
                "es": CatCMAEvolutionStrategy,
                "es_kwargs": {"layout": ParamLayout.from_param_space(space)},
            }

        return [
            EvolutionStrategyEmitter(
                archive,
                x0=_x0(rng, x0_pool, dim),
                sigma0=float(sigma0),
                ranker=ranker,
                selection_rule=selection_rule,
                restart_rule=restart_rule,
                lower_bounds=lower_bounds,
                upper_bounds=upper_bounds,
                batch_size=int(batch_size),
                seed=seed + i,
                **es_args,
            )
            for i in range(n_emitters)
        ]

    if operator == "random":
        return [
            RandomEmitter(
                archive,
                store_archive=store_archive,
                space=space,
                batch_size=batch_size,
                mutation_sigma=mutation_sigma,
                cat_mutation_prob=cat_mutation_prob,
                seed=seed + i,
            )
            for i in range(n_emitters)
        ]

    if operator == "uniform":
        return [
            UniformEmitter(
                archive,
                space=space,
                batch_size=batch_size,
                seed=seed + i,
            )
            for i in range(n_emitters)
        ]

    raise ValueError(
        f"Unknown operator {operator!r}. Expected 'cma', 'catcma', 'random', or 'uniform'."
    )
