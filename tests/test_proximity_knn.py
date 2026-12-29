"""The k-NN index and ``BoundedProximityArchive.add`` against SciPy / stock pyribs.

``BoundedProximityArchive`` reimplements ``ProximityArchive.add`` so that no KD-tree
is rebuilt. These tests are what guards that copy across pyribs upgrades.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from ribs.archives import ProximityArchive
from scipy.spatial import KDTree

from qdexplore.archives.knn import TorchKnn
from qdexplore.archives.proximity import BoundedProximityArchive

DIM = 32
DEVICES = [["cpu"], ["cpu", "cpu", "cpu"]]
if torch.cuda.is_available():
    DEVICES.append([f"cuda:{i}" for i in range(torch.cuda.device_count())])


def _index(rows, **kwargs):
    index = TorchKnn(rows.shape[1], lambda idx: rows[idx], **kwargs)
    index.write(np.arange(len(rows)), rows)
    return index


# ===================================================================
# TorchKnn vs KDTree
# ===================================================================

@pytest.mark.parametrize("devices", DEVICES, ids=lambda d: f"{d[0]}x{len(d)}")
@pytest.mark.parametrize("k", [1, 15])
def test_query_matches_kdtree(devices, k):
    rng = np.random.default_rng(0)
    rows, queries = rng.normal(size=(5000, DIM)), rng.normal(size=(101, DIM))
    # chunk_rows does not divide the row count, and the last chunk has < k rows.
    dists, indices = _index(rows, devices=devices, chunk_rows=833).query(queries, k=k)
    ref_dists, ref_indices = KDTree(rows).query(queries, k=k)
    np.testing.assert_array_equal(indices, ref_indices)
    np.testing.assert_allclose(dists, ref_dists, rtol=1e-12)


def test_query_is_exact_for_an_off_centre_cluster():
    """CLAP-like scale: norms ~0.6, distances ~0.05, so the float32 scan loses digits."""
    rng = np.random.default_rng(1)
    rows = 0.1 + 0.01 * rng.normal(size=(2000, DIM))
    queries = 0.1 + 0.01 * rng.normal(size=(50, DIM))
    dists, _ = _index(rows).query(queries, k=15)
    ref_dists, _ = KDTree(rows).query(queries, k=15)
    np.testing.assert_allclose(dists, ref_dists, rtol=1e-12)


def test_write_overwrites_and_grows():
    rng = np.random.default_rng(2)
    rows = rng.normal(size=(3000, DIM))
    index = TorchKnn(DIM, lambda idx: rows[idx])
    for lo in range(0, 3000, 700):
        index.write(np.arange(lo, min(lo + 700, 3000)), rows[lo : lo + 700])
    rows[[5, 2999]] = rng.normal(size=(2, DIM))
    index.write(np.array([5, 2999]), rows[[5, 2999]])
    assert len(index) == 3000
    dists, indices = index.query(rows[[5, 2999]], k=1)
    np.testing.assert_array_equal(indices, [5, 2999])
    np.testing.assert_allclose(dists, 0.0)


@pytest.mark.parametrize("devices", DEVICES, ids=lambda d: f"{d[0]}x{len(d)}")
def test_full_embedding_space_across_blocks(devices):
    """measure_space: clap: 512-d unit float32 rows, appended and overwritten over many blocks."""
    rng = np.random.default_rng(6)
    unit = lambda n: (lambda x: x / np.linalg.norm(x, axis=1, keepdims=True))(
        rng.normal(size=(n, 512)).astype(np.float32))
    rows, queries = unit(1000), unit(20)
    index = TorchKnn(512, lambda idx: rows[idx], devices=devices, chunk_rows=64)
    for lo in range(0, 1000, 150):
        index.write(np.arange(lo, min(lo + 150, 1000)), rows[lo : lo + 150])
    changed = np.array([999, 0, 63, 64, 500])  # unsorted, on block edges
    rows[changed] = unit(5)
    index.write(changed, rows[changed])
    dists, indices = index.query(queries, k=15)
    ref_dists, ref_indices = KDTree(rows.astype(np.float64)).query(queries, k=15)
    np.testing.assert_array_equal(indices, ref_indices)
    np.testing.assert_allclose(dists, ref_dists, rtol=1e-6)


def test_exact_ties_resolve_to_oldest_row():
    rows = np.zeros((40, DIM))
    _, indices = _index(rows).query(np.ones((2, DIM)), k=3)
    np.testing.assert_array_equal(indices, [[0, 1, 2]] * 2)


# ===================================================================
# BoundedProximityArchive vs ProximityArchive
# ===================================================================

def _pair(local_competition, threshold):
    kwargs = dict(
        solution_dim=4, measure_dim=DIM, k_neighbors=15, novelty_threshold=threshold,
        local_competition=local_competition, extra_fields={"clap": ((6,), np.float32)},
        seed=0,
    )
    return (
        BoundedProximityArchive(measure_ranges=[(-4.0, 4.0)] * DIM, **kwargs),
        ProximityArchive(**kwargs),
    )


def _batch(rng, n):
    # Clusters of different density, so every batch has novel and non-novel rows.
    scale = rng.choice([0.02, 0.1, 0.3], size=(n, 1))
    return {
        "solution": rng.normal(size=(n, 4)),
        "objective": rng.integers(0, 6, size=n).astype(np.float64),  # many ties
        "measures": rng.integers(0, 2, size=(n, 1)) + scale * rng.normal(size=(n, DIM)),
        "clap": rng.normal(size=(n, 6)).astype(np.float32),
    }


def _assert_same(ours, stock, info, ref_info):
    assert info.keys() == ref_info.keys()
    for name, ref in ref_info.items():
        assert info[name].dtype == ref.dtype, name
        np.testing.assert_allclose(info[name], ref, rtol=1e-10, err_msg=name)
    data, ref_data = ours.data(), stock.data()
    for name, ref in ref_data.items():
        np.testing.assert_array_equal(data[name], ref, err_msg=name)
    for name in ("num_elites", "qd_score", "obj_max", "obj_mean", "coverage"):
        np.testing.assert_allclose(getattr(ours.stats, name), getattr(stock.stats, name))
    assert ours.best_elite["index"] == stock.best_elite["index"]


@pytest.mark.parametrize("local_competition", [False, True])
def test_add_matches_stock_archive(local_competition):
    ours, stock = _pair(local_competition, threshold=0.8)
    rng = np.random.default_rng(3)
    seen = set()
    # The first batch hits the empty archive, the next ones have fewer than k elites.
    for n in [1, 3, 5, 40, *[120] * 25]:
        batch = _batch(rng, n)
        info, ref_info = ours.add(**batch), stock.add(**batch)
        _assert_same(ours, stock, info, ref_info)
        seen |= set(info["status"].tolist())
    assert seen == ({0, 1, 2} if local_competition else {0, 2})
    assert len(ours) > 128  # outgrew initial_capacity


@pytest.mark.parametrize("local_competition", [False, True])
def test_add_nothing_novel_and_clear(local_competition):
    ours, stock = _pair(local_competition, threshold=100.0)
    rng = np.random.default_rng(4)
    for _ in range(3):  # everything after the first batch is below the threshold
        batch = _batch(rng, 30)
        _assert_same(ours, stock, ours.add(**batch), stock.add(**batch))
    assert len(ours) == 30
    ours.clear()
    stock.clear()
    batch = _batch(rng, 20)
    _assert_same(ours, stock, ours.add(**batch), stock.add(**batch))
    assert len(ours) == 20


def test_objective_none_defaults_to_zero_without_local_competition():
    batch = _batch(np.random.default_rng(5), 10) | {"objective": None}
    ours, stock = _pair(False, threshold=0.8)
    _assert_same(ours, stock, ours.add(**batch), stock.add(**batch))
    with pytest.raises(ValueError):
        _pair(True, threshold=0.8)[0].add(**batch)
