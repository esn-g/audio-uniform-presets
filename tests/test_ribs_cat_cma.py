"""Tests for ribs_cat_cma.py — CatCMA pyribs adapter."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

# Run from repo root or novelty_search/
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ribs_cat_cma import (
    CatCMAEvolutionStrategy,
    ParamLayout,
    PatchedCatCMA,
    assemble_solution,
    ranking_indices_to_minimization,
    ranking_to_minimization,
    split_x0,
)


def toy_layout() -> ParamLayout:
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


def test_assemble_and_split_x0_roundtrip():
    layout = toy_layout()
    x_cont = np.array([0.2, 0.8])
    c = np.zeros((3, 4), dtype=bool)
    c[0, 1] = True
    c[1, 0] = True
    c[2, 3] = True
    full = assemble_solution(x_cont, c, layout)
    assert full.shape == (5,)
    assert np.allclose(full[[0, 1]], [0.2, 0.8])
    assert full[2] == 0.5
    assert full[3] == 0.0
    assert full[4] == 1.0

    x_mean, cat_param = split_x0(full, layout)
    assert x_mean.shape == (2,)
    assert np.allclose(x_mean, [0.2, 0.8])
    assert cat_param is not None
    assert cat_param.shape[0] == 3


def test_ranking_to_minimization_handles_inf():
    rv = np.array([1.0, np.inf, 0.5])
    out = ranking_to_minimization(rv)
    assert out[1] < out[0]
    assert out[1] < out[2]


def test_ranking_indices_to_minimization_two_stage_order():
    """Same status, different value — rank position must break the tie."""
    # Solutions 0,1: new cell (status=2); 2: improved (status=1). Values favor 1 over 0.
    ranking_values = np.array([[2.0, 0.3], [2.0, 0.8], [1.0, 1.5]])
    ranking_indices = np.flip(np.lexsort(np.flip(ranking_values, axis=-1).T))
    assert ranking_indices[0] == 1  # best new cell by value
    assert ranking_indices[1] == 0
    assert ranking_indices[2] == 2

    fitness = ranking_indices_to_minimization(ranking_indices, batch_size=3)
    assert fitness[1] < fitness[0] < fitness[2]


def test_ranking_indices_status_only_would_tie():
    """Using status column alone would tie 0 and 1; indices preserve order."""
    ranking_values = np.array([[2.0, 0.1], [2.0, 0.9], [0.0, 0.0]])
    ranking_indices = np.flip(np.lexsort(np.flip(ranking_values, axis=-1).T))
    status_only = ranking_to_minimization(ranking_values[:, 0])
    assert status_only[0] == status_only[1]  # old bug: tied fitness

    fitness = ranking_indices_to_minimization(ranking_indices, batch_size=3)
    assert fitness[1] < fitness[0]  # index 1 ranked above index 0


def test_ask_shape():
    layout = toy_layout()
    es = CatCMAEvolutionStrategy(
        sigma0=0.2,
        solution_dim=5,
        batch_size=12,
        seed=0,
        lower_bounds=np.zeros(5),
        upper_bounds=np.ones(5),
        layout=layout,
    )
    sols = es.ask()
    assert sols.shape == (12, 5)
    assert len(es._batch_pairs) == 12


def test_tell_updates_optimizer():
    layout = toy_layout()
    es = CatCMAEvolutionStrategy(
        sigma0=0.2,
        solution_dim=5,
        batch_size=12,
        seed=1,
        lower_bounds=np.zeros(5),
        upper_bounds=np.ones(5),
        layout=layout,
    )
    es.ask()
    gen_before = es._opt.generation
    ranking_values = np.linspace(1.0, 0.0, 12)
    ranking_indices = np.argsort(-ranking_values)
    es.tell(ranking_indices, ranking_values, num_parents=6)
    assert es._opt.generation == gen_before + 1


def test_tell_skips_when_num_parents_zero():
    layout = toy_layout()
    es = CatCMAEvolutionStrategy(
        sigma0=0.2,
        solution_dim=5,
        batch_size=12,
        seed=2,
        lower_bounds=np.zeros(5),
        upper_bounds=np.ones(5),
        layout=layout,
    )
    es.ask()
    gen_before = es._opt.generation
    ranking_values = np.ones(12)
    ranking_indices = np.arange(12)
    es.tell(ranking_indices, ranking_values, num_parents=0)
    assert es._opt.generation == gen_before


def test_reset_from_flat_x0():
    layout = toy_layout()
    es = CatCMAEvolutionStrategy(
        sigma0=0.2,
        solution_dim=5,
        batch_size=12,
        seed=3,
        lower_bounds=np.zeros(5),
        upper_bounds=np.ones(5),
        layout=layout,
    )
    x0 = np.array([0.3, 0.7, 0.5, 1.0, 0.75])
    es.reset(x0)
    assert np.allclose(es._opt.mean, [0.3, 0.7])


def test_unbounded_continuous_passes_no_bounds():
    layout = toy_layout()
    es = CatCMAEvolutionStrategy(
        sigma0=0.2,
        solution_dim=5,
        batch_size=12,
        seed=4,
        lower_bounds=np.full(5, -np.inf),
        upper_bounds=np.full(5, np.inf),
        layout=layout,
    )
    assert es._cont_bounds is None
    sols = es.ask(batch_size=8)
    assert sols.shape == (8, 5)


def test_uses_patched_catcma():
    """Wiring check: the ES must construct PatchedCatCMA, not stock cmaes.CatCMA."""
    layout = toy_layout()
    es = CatCMAEvolutionStrategy(
        sigma0=0.2,
        solution_dim=5,
        batch_size=12,
        seed=5,
        lower_bounds=np.zeros(5),
        upper_bounds=np.ones(5),
        layout=layout,
    )
    assert isinstance(es._opt, PatchedCatCMA)


def test_no_false_restart_from_rank_position_fitness():
    """Sustained rank-position fitness (best always 0.0) must not trip should_stop.

    Stock ``cmaes.CatCMA.should_stop()`` would fire once
    ``generation > 10 + ceil(30 * n_continuous / population_size)`` -- for this
    toy layout (n_continuous=2, population_size=12) that's generation 16. Run
    well past that threshold and assert should_stop() never fires.
    """
    layout = toy_layout()
    es = CatCMAEvolutionStrategy(
        sigma0=0.2,
        solution_dim=5,
        batch_size=12,
        seed=6,
        lower_bounds=np.zeros(5),
        upper_bounds=np.ones(5),
        layout=layout,
    )
    rng = np.random.default_rng(0)
    n_generations = 40
    funhist_term = 10 + int(np.ceil(30 * 2 / 12))
    assert n_generations > funhist_term

    for gen in range(n_generations):
        es.ask()
        ranking_indices = rng.permutation(12)
        ranking_values = np.arange(12, 0, -1, dtype=np.float64)
        es.tell(ranking_indices, ranking_values, num_parents=6)
        assert not es.check_stop(ranking_values), (
            f"should_stop() fired at generation {gen} (funhist_term={funhist_term}) "
            "-- the funhist false-positive appears to have regressed"
        )


def test_should_stop_still_catches_divergence():
    """The divergence safety check (sigma * max(D) > tolxup) must still fire."""
    opt = PatchedCatCMA(mean=np.zeros(2), sigma=1.0, cat_num=np.array([2, 2]), seed=0)
    assert opt.should_stop() is False
    # Identity covariance -> D == [1, 1]; push sigma past tolxup (1e4).
    opt._sigma = 2e4
    assert opt.should_stop() is True


def test_should_stop_still_catches_ill_conditioning():
    """The ill-conditioning safety check (condition number > tolconditioncov) must still fire."""
    opt = PatchedCatCMA(mean=np.zeros(2), sigma=1.0, cat_num=np.array([2, 2]), seed=0)
    assert opt.should_stop() is False
    # Force a badly-conditioned covariance (condition number ~1e15 > tolconditioncov 1e14)
    # while keeping sigma * max(D) small so the divergence check doesn't mask it.
    opt._C = np.diag([1e-2, 1e-32])
    opt._B = None
    opt._D = None
    assert opt.should_stop() is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
