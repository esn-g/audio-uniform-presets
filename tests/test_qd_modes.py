"""Unit + integration tests for the pyribs-based qd_explore stack.

Unit: BoundedProximityArchive bounds, centroid cache, DensityArchiveWithRestarts
delegation. Integration: Scheduler + cma/catcma emitters across every
mode x ranker combination on synthetic evaluations.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest


from ribs.schedulers import Scheduler

from qdexplore.archives.proximity import BoundedProximityArchive
from qdexplore.archives.cvt import SafeRestartCVTArchive, get_or_make_centroids
from ribs.archives import CVTArchive
from qdexplore.archives.modes import (
    DensityArchiveWithRestarts,
    archive_add_fields,
    make_archives,
    resolve_ranker,
    save_archive,
    seed_archive,
)

N_PARAMS = 6
MEASURE_DIM = 3
EMBEDDING_DIM = 7
RANGES = [(-4.0, 4.0)] * MEASURE_DIM


def _toy_space():
    from qdexplore.params import ParamSpace

    return ParamSpace(
        n_params=N_PARAMS,
        continuous_idx=np.array([0, 1, 2, 3], dtype=int),
        discrete_idx=np.array([4, 5], dtype=int),
        cat_values=[
            np.array([0.0, 0.5, 1.0]),
            np.array([0.0, 0.25, 0.5, 0.75, 1.0]),
        ],
        discrete_ordered=[True, True],
    )


def _base_cfg(tmp_path: Path) -> dict:
    return {
        "k_neighbors": 3,
        "novelty_threshold": 0.05,
        "cvt_cells": 256,
        "cvt_seed": 7,
        "cvt_learning_rate": 0.05,
        "cvt_threshold_min": 0.0,
        "dds_buffer_size": 500,
        "dds_bandwidth": 0.5,
        "store_clap": True,
    }


def _make(mode, tmp_path, seed=3, ranker=None):
    cfg = _base_cfg(tmp_path)
    if mode == "ns-cvt":
        cfg = {**cfg, "cvt_cells": 256}
    return make_archives(
        mode,
        solution_dim=N_PARAMS,
        measure_dim=MEASURE_DIM,
        embedding_dim=EMBEDDING_DIM,
        measure_ranges=RANGES,
        cfg=cfg,
        centroid_dir=tmp_path / "centroids",
        seed=seed,
        ranker=ranker,
    )


# ===================================================================
# Unit: BoundedProximityArchive
# ===================================================================

def test_bounded_archive_exposes_bounds():
    archive = BoundedProximityArchive(
        measure_ranges=[(-1.0, 2.0), (0.0, 5.0)],
        solution_dim=4,
        measure_dim=2,
        k_neighbors=2,
        novelty_threshold=0.1,
        local_competition=False,
        seed=0,
    )
    np.testing.assert_allclose(archive.lower_bounds, [-1.0, 0.0])
    np.testing.assert_allclose(archive.upper_bounds, [2.0, 5.0])


def test_bounded_archive_does_not_clip_adds():
    archive = BoundedProximityArchive(
        measure_ranges=[(-1.0, 1.0), (-1.0, 1.0)],
        solution_dim=2,
        measure_dim=2,
        k_neighbors=2,
        novelty_threshold=0.1,
        local_competition=False,
        seed=0,
    )
    # Measures way outside the declared ranges must still be inserted verbatim.
    out_of_range = np.array([[10.0, -10.0]])
    archive.add(
        solution=np.zeros((1, 2)), objective=np.zeros(1), measures=out_of_range
    )
    stored = archive.data("measures")
    np.testing.assert_allclose(stored, out_of_range)


def test_bounded_archive_rejects_bad_ranges():
    kwargs = dict(
        solution_dim=2,
        measure_dim=2,
        k_neighbors=2,
        novelty_threshold=0.1,
        local_competition=False,
    )
    with pytest.raises(ValueError):
        BoundedProximityArchive(measure_ranges=[(-1.0, 1.0)], **kwargs)
    with pytest.raises(ValueError):
        BoundedProximityArchive(
            measure_ranges=[(-1.0, 1.0), (2.0, 2.0)], **kwargs
        )


# ===================================================================
# Unit: centroid cache
# ===================================================================

def test_centroid_cache_shape_determinism_and_reload(tmp_path):
    path1 = get_or_make_centroids(
        tmp_path, n_cells=100, measure_ranges=RANGES, seed=11
    )
    c1 = np.load(path1)
    assert c1.shape == (100, MEASURE_DIM)
    for d in range(MEASURE_DIM):
        assert c1[:, d].min() >= RANGES[d][0]
        assert c1[:, d].max() <= RANGES[d][1]

    # Second call must reuse the cached file (identical mtime, identical data).
    mtime = path1.stat().st_mtime_ns
    path2 = get_or_make_centroids(
        tmp_path, n_cells=100, measure_ranges=RANGES, seed=11
    )
    assert path2 == path1
    assert path2.stat().st_mtime_ns == mtime
    np.testing.assert_array_equal(np.load(path2), c1)

    # Different seed -> different file and different centroids.
    path3 = get_or_make_centroids(
        tmp_path, n_cells=100, measure_ranges=RANGES, seed=12
    )
    assert path3 != path1
    assert not np.allclose(np.load(path3), c1)


# ===================================================================
# Unit: DensityArchiveWithRestarts
# ===================================================================

def test_density_archive_delegates_sample_elites(tmp_path):
    archives = _make("dds", tmp_path)
    assert isinstance(archives.archive, DensityArchiveWithRestarts)
    assert archives.archive.solution_dim == N_PARAMS
    assert "solution" in archives.archive.dtypes

    # Empty store -> uniform fallback (no crash).
    sampled = archives.archive.sample_elites(2)["solution"]
    assert sampled.shape == (2, N_PARAMS)

    # After seeding the store, sampling delegates to it.
    rng = np.random.default_rng(0)
    sols = rng.uniform(size=(5, N_PARAMS))
    seed_archive(
        archives.store,
        solutions=sols,
        objectives=None,
        measures=rng.uniform(-1, 1, size=(5, MEASURE_DIM)),
    )
    assert len(archives.store) > 0
    sampled = archives.archive.sample_elites(3)["solution"]
    assert sampled.shape == (3, N_PARAMS)
    # Every sampled row must be one of the stored solutions.
    stored = archives.store.data("solution")
    for row in sampled:
        assert np.any(np.all(np.isclose(stored, row), axis=1))


def test_density_archive_add_ignores_extra_fields(tmp_path):
    archives = _make("dds", tmp_path)
    rng = np.random.default_rng(0)
    info = archives.archive.add(
        solution=rng.uniform(size=(4, N_PARAMS)),
        objective=np.zeros(4),
        measures=rng.uniform(-1, 1, size=(4, MEASURE_DIM)),
        clap=rng.uniform(size=(4, EMBEDDING_DIM)).astype(np.float32),
        audible=np.ones((4, 1), dtype=np.int8),
    )
    assert "density" in info
    assert np.all(info["status"] == 2)


# ===================================================================
# Unit: CMA-MAE dual CVT archives
# ===================================================================

def test_cma_mae_has_iteration_and_result_archives(tmp_path):
    archives = _make("cma-mae", tmp_path)
    assert isinstance(archives.archive, SafeRestartCVTArchive)
    assert isinstance(archives.result_archive, CVTArchive)
    assert archives.archive is not archives.result_archive
    assert archives.store is archives.result_archive


# ===================================================================
# Unit: ranker resolution
# ===================================================================

def test_resolve_ranker_defaults_and_validation():
    assert resolve_ranker("ns", None) == "nov"
    assert resolve_ranker("nslc", None) == "2imp"
    assert resolve_ranker("cma-mae", None) == "imp"
    assert resolve_ranker("dds", None) == "density"
    assert resolve_ranker("ns", "rd") == "rd"
    assert resolve_ranker("ns", "2imp") == "2imp"
    assert resolve_ranker("ns-cvt", None) == "2imp"
    assert resolve_ranker("ns-cvt", "2imp") == "2imp"
    with pytest.raises(ValueError):
        resolve_ranker("ns", "2rd")
    with pytest.raises(ValueError):
        resolve_ranker("ns-cvt", "nov")
    with pytest.raises(ValueError):
        resolve_ranker("cma-mae", "nov")
    with pytest.raises(ValueError):
        resolve_ranker("bogus", None)


def test_ns_2imp_enables_local_competition(tmp_path):
    archives = _make("ns", tmp_path, ranker="2imp")
    assert archives.archive.local_competition is True


def test_ns_nov_disables_local_competition(tmp_path):
    archives = _make("ns", tmp_path, ranker="nov")
    assert archives.archive.local_competition is False


# ===================================================================
# Integration: Scheduler + emitters across all mode x ranker combos
# ===================================================================

def _synthetic_eval(solutions: np.ndarray, rng: np.random.Generator):
    """Deterministic measures + quality + clap/audible for a batch."""
    proj = np.linspace(-1.0, 1.0, N_PARAMS * MEASURE_DIM).reshape(
        N_PARAMS, MEASURE_DIM
    )
    measures = solutions @ proj + 0.01 * rng.normal(size=(len(solutions), MEASURE_DIM))
    quality = 1.0 / (1.0 + np.exp(-solutions.sum(axis=1)))  # in (0, 1)
    clap = rng.normal(size=(len(solutions), EMBEDDING_DIM)).astype(np.float32)
    audible = rng.integers(0, 2, size=len(solutions)).astype(np.int8)
    return measures, quality, clap, audible


def _run_combo(mode, ranker, operator, tmp_path, n_iters=4):
    from qdexplore.emitters.operators import make_emitters
    from qdexplore.engine import tell_with_info
    from qdexplore.archives.modes import mode_uses_quality

    archives = _make(mode, tmp_path, ranker=ranker)
    emitters = make_emitters(
        operator,
        archive=archives.archive,
        store_archive=archives.store,
        space=_toy_space(),
        n_emitters=2,
        batch_size=8,
        sigma0=0.2,
        mutation_sigma=0.1,
        ranker=ranker,
        seed=5,
    )
    scheduler = Scheduler(
        archives.archive, emitters, result_archive=archives.result_archive
    )

    rng = np.random.default_rng(9)
    for _ in range(n_iters):
        solutions = scheduler.ask()
        assert solutions.shape == (16, N_PARAMS)
        measures, quality, clap, audible = _synthetic_eval(solutions, rng)
        objective = (
            quality if mode_uses_quality(mode)
            else np.zeros(len(solutions), dtype=np.float64)
        )
        fields = archive_add_fields(
            archives.store, embeddings=clap, audible=audible, n=len(solutions)
        )
        add_info = tell_with_info(scheduler, objective, measures, **fields)
        assert len(add_info["status"]) == 16

    assert len(archives.store) > 0
    out = save_archive(archives.store, tmp_path / "out", f"{mode}_{ranker}_{operator}")
    with np.load(out) as z:
        assert z["presets"].shape[1] == N_PARAMS
        assert z["clap"].shape[1] == EMBEDDING_DIM
        assert len(z["audible"]) == len(z["presets"])


ES_COMBOS = [
    ("ns", "nov"), ("ns", "rd"), ("ns", "2imp"),
    ("ns-cvt", "2imp"),
    ("nslc", "2imp"), ("nslc", "2rd"), ("nslc", "nslc"),
    ("cma-mae", "imp"), ("cma-mae", "2imp"),
    ("dds", "density"),
]


@pytest.mark.parametrize("mode,ranker", ES_COMBOS)
@pytest.mark.parametrize("operator", ["cma", "catcma"])
def test_scheduler_smoke_es(mode, ranker, operator, tmp_path):
    _run_combo(mode, ranker, operator, tmp_path)


@pytest.mark.parametrize("operator", ["random", "uniform"])
def test_scheduler_smoke_baselines(operator, tmp_path):
    _run_combo("ns", "nov", operator, tmp_path)


@pytest.mark.parametrize("mode", ["ns", "nslc", "ns-cvt", "cma-mae", "dds"])
def test_embedding_as_measures_is_stored_once(mode, tmp_path):
    """measure_space: clap passes embedding_dim=None: no ``clap`` field, lossless measures."""
    archives = make_archives(
        mode, solution_dim=N_PARAMS, measure_dim=EMBEDDING_DIM, embedding_dim=None,
        measure_ranges=[(-1.0, 1.0)] * EMBEDDING_DIM, cfg=_base_cfg(tmp_path),
        centroid_dir=tmp_path / "centroids", seed=3,
    )
    rng = np.random.default_rng(2)
    emb = rng.normal(size=(20, EMBEDDING_DIM)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    fields = archive_add_fields(
        archives.store, embeddings=emb, audible=np.ones(20, dtype=np.int8), n=20
    )
    assert "clap" not in fields
    archives.store.add(rng.uniform(size=(20, N_PARAMS)), np.ones(20), emb, **fields)
    out = save_archive(archives.store, tmp_path / "out", mode)
    with np.load(out) as z:
        assert "clap" not in z
        assert len(z["measures"]) > 0
        assert set(map(tuple, z["measures"].astype(np.float32))) <= set(map(tuple, emb))
        if mode in ("ns", "nslc", "dds"):
            assert z["measures"].dtype == np.float32


def test_seed_archive_and_x0_pool(tmp_path):
    """seed_archive fills the store and legacy archives without clap work."""
    archives = _make("nslc", tmp_path)
    rng = np.random.default_rng(1)
    n_added = seed_archive(
        archives.store,
        solutions=rng.uniform(size=(10, N_PARAMS)),
        objectives=rng.uniform(size=10),
        measures=rng.uniform(-2, 2, size=(10, MEASURE_DIM)),
        clap=None,   # legacy npz without clap -> zero-filled
        audible=None,
    )
    assert n_added > 0
    data = archives.store.data(["clap", "audible"], return_type="dict")
    assert np.all(data["clap"] == 0.0)
    assert np.all(data["audible"] == 0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
