"""Integration smoke test: CatCMAEvolutionStrategy + EvolutionStrategyEmitter."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ribs.archives import GridArchive
from ribs.emitters import EvolutionStrategyEmitter
from ribs.schedulers import Scheduler

from ribs_cat_cma import CatCMAEvolutionStrategy, ParamLayout


def _toy_layout() -> ParamLayout:
    return ParamLayout(
        n_params=5,
        continuous_idx=np.array([0, 1], dtype=int),
        discrete_idx=np.array([2, 3, 4], dtype=int),
        cat_values=(
            np.array([0.0, 0.5, 1.0]),
            np.array([0.0, 1.0]),
            np.array([0.25, 0.5, 0.75, 1.0]),
        ),
    )


def _mixed_objective(solutions: np.ndarray) -> np.ndarray:
    """Simple mixed objective: minimize continuous distance to target."""
    target = np.array([0.4, 0.6, 0.5, 1.0, 0.75])
    return -np.sum((solutions - target) ** 2, axis=1)


def test_evolution_strategy_emitter_smoke():
    layout = _toy_layout()
    n_params = layout.n_params
    lo = np.zeros(n_params)
    hi = np.ones(n_params)

    archive = GridArchive(
        solution_dim=n_params,
        dims=[10, 10],
        ranges=[(0.0, 1.0), (0.0, 1.0)],
    )
    x0 = np.array([0.5, 0.5, 0.5, 0.0, 0.5], dtype=np.float64)
    emitter = EvolutionStrategyEmitter(
        archive=archive,
        x0=x0,
        sigma0=0.15,
        es=CatCMAEvolutionStrategy,
        es_kwargs={"layout": layout},
        ranker="2imp",
        selection_rule="mu",
        restart_rule="basic",
        batch_size=12,
        seed=42,
        lower_bounds=lo,
        upper_bounds=hi,
    )
    scheduler = Scheduler(archive, [emitter])

    for _ in range(5):
        solutions = scheduler.ask()
        objectives = _mixed_objective(solutions)
        measures = solutions[:, :2]
        scheduler.tell(objectives, measures)

    assert archive.stats.num_elites > 0
    assert emitter.itrs == 5


if __name__ == "__main__":
    test_evolution_strategy_emitter_smoke()
    print("smoke test passed")
