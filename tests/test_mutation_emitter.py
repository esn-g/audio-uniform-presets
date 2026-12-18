"""Unit tests for synth-aware random mutation (ParamSpace helpers + RandomEmitter)."""

from __future__ import annotations

import numpy as np
import pytest

from qdexplore.params import ParamSpace, mutate_continuous, mutate_discrete, sample_uniform_solutions
from qdexplore.emitters.operators import RandomEmitter


def _test_space() -> ParamSpace:
    return ParamSpace(
        n_params=5,
        continuous_idx=np.array([0, 1], dtype=int),
        discrete_idx=np.array([2, 3, 4], dtype=int),
        cat_values=[
            np.array([0.0, 0.5, 1.0]),           # ordered discrete num
            np.array([0.0, 1.0]),                 # ordered bin
            np.array([0.0, 0.33, 0.66, 1.0]),     # unordered cat
        ],
        continuous_lo=np.array([0.0, 0.45], dtype=np.float64),
        continuous_hi=np.array([0.5, 1.0], dtype=np.float64),
        discrete_ordered=[True, True, False],
    )


class _MockStore:
    def __init__(self, solutions: np.ndarray) -> None:
        self.solution_dim = solutions.shape[1]
        self._solutions = solutions

    def __len__(self) -> int:
        return len(self._solutions)

    def sample_elites(self, n: int) -> dict:
        reps = int(np.ceil(n / len(self._solutions)))
        sampled = np.tile(self._solutions, (reps, 1))[:n]
        return {"solution": sampled}


class _MockArchive:
    solution_dim = 5
    dtypes = {"solution": np.float64}


def test_mutate_continuous_only():
    space = _test_space()
    rng = np.random.default_rng(0)
    parent = np.tile([0.25, 0.5, 0.5, 1.0, 0.33], (32, 1))
    child = parent.copy()
    mutate_continuous(child, space, rng, sigma=0.05)
    mutate_discrete(child, space, rng, prob=0.0)
    assert np.any(child[:, space.continuous_idx] != parent[:, space.continuous_idx])
    assert np.all(child[:, space.discrete_idx] == parent[:, space.discrete_idx])
    assert np.all(child[:, 0] >= space.continuous_lo[0])
    assert np.all(child[:, 0] <= space.continuous_hi[0])
    assert np.all(child[:, 1] >= space.continuous_lo[1])
    assert np.all(child[:, 1] <= space.continuous_hi[1])


def test_mutate_discrete_only():
    space = _test_space()
    rng = np.random.default_rng(1)
    parent = np.tile([0.25, 0.5, 0.5, 1.0, 0.33], (64, 1))
    child = parent.copy()
    mutate_continuous(child, space, rng, sigma=0.0)
    mutate_discrete(child, space, rng, prob=1.0)
    assert np.all(child[:, space.continuous_idx] == parent[:, space.continuous_idx])
    assert np.any(child[:, space.discrete_idx] != parent[:, space.discrete_idx])


def test_ordered_discrete_neighbor():
    space = _test_space()
    rng = np.random.default_rng(2)
    parent = np.array([[0.25, 0.5, 0.5, 1.0, 0.33]])
    child = parent.copy()
    mutate_discrete(child, space, rng, prob=1.0)
    values = space.cat_values[0]
    pk = int(np.argmin(np.abs(parent[0, 2] - values)))
    ck = int(np.argmin(np.abs(child[0, 2] - values)))
    assert abs(ck - pk) == 1


def test_unordered_cat_differs():
    space = _test_space()
    rng = np.random.default_rng(3)
    parent = np.array([[0.25, 0.5, 0.5, 1.0, 0.33]])
    child = parent.copy()
    mutate_discrete(child, space, rng, prob=1.0)
    assert child[0, 4] != parent[0, 4]


def test_continuous_respects_narrow_interval():
    space = _test_space()
    rng = np.random.default_rng(4)
    parent = np.full((100, space.n_params), 0.25)
    child = parent.copy()
    mutate_continuous(child, space, rng, sigma=0.2)
    assert np.all(child[:, 0] <= 0.5 + 1e-12)
    assert np.all(child[:, 0] >= 0.0 - 1e-12)


def test_sample_uniform_discrete_levels():
    space = _test_space()
    rng = np.random.default_rng(5)
    batch = sample_uniform_solutions(space, rng, batch_size=50)
    for j, idx in enumerate(space.discrete_idx):
        assert np.all(np.isin(batch[:, idx], space.cat_values[j]))


def test_random_emitter_cold_start():
    space = _test_space()
    store = _MockStore(np.empty((0, space.n_params)))
    emitter = RandomEmitter(
        _MockArchive(),
        store_archive=store,
        space=space,
        batch_size=16,
        mutation_sigma=0.05,
        cat_mutation_prob=0.2,
        seed=6,
    )
    out = emitter.ask()
    assert out.shape == (16, space.n_params)
    for j, idx in enumerate(space.discrete_idx):
        assert np.all(np.isin(out[:, idx], space.cat_values[j]))


def test_random_emitter_mutates_elites():
    space = _test_space()
    parent = np.tile([0.25, 0.5, 0.5, 1.0, 0.33], (4, 1))
    store = _MockStore(parent)
    emitter = RandomEmitter(
        _MockArchive(),
        store_archive=store,
        space=space,
        batch_size=32,
        mutation_sigma=0.05,
        cat_mutation_prob=1.0,
        seed=7,
    )
    out = emitter.ask()
    assert out.shape == (32, space.n_params)
    assert np.any(out != np.tile(parent, (8, 1)))
