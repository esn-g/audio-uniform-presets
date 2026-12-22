"""``ProximityArchive`` subclass with measure-space bounds and a GPU k-NN index.

**k-NN.** The stock archive queries a single-threaded KD-tree and rebuilds it on
every add, which makes ``tell`` grow linearly with the archive. Here the tree is
replaced by :class:`qdexplore.archives.knn.TorchKnn`, an exact search with the same
``query`` interface, so ``compute_novelty`` and ``index_of`` are inherited. ``add``
is reimplemented because pyribs rebuilds the tree inside it;
``tests/test_proximity_knn.py`` checks it against the stock archive.

**Bounds.** ``RandomDirectionRanker`` / ``TwoStageRandomDirectionRanker`` scale
their random direction by ``archive.upper_bounds - archive.lower_bounds``, which the stock
``ProximityArchive`` does not provide (it tessellates an unbounded measure
space). This subclass attaches the per-dimension ``(min, max)`` ranges computed
from the PCA seed embeddings (``get_or_train_pca``) purely as metadata:

* the bounds are **only** read by the random-direction rankers;
* solutions whose measures fall outside the ranges are still inserted normally.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ribs._utils import validate_batch
from ribs.archives import ProximityArchive

from qdexplore.archives.knn import TorchKnn


class BoundedProximityArchive(ProximityArchive):
    """A ``ProximityArchive`` exposing ``lower_bounds`` / ``upper_bounds``.

    Args:
        measure_ranges: Sequence of ``measure_dim`` ``(min, max)`` pairs, one per
            measure dimension (from PCA ``measure_ranges``).
        knn_devices: Torch devices for the k-NN search; the queries are split
            evenly across them.
        knn_chunk_rows: Archive rows scanned per step on each device.
        **kwargs: Forwarded verbatim to :class:`ribs.archives.ProximityArchive`.
    """

    def __init__(
        self,
        *,
        measure_ranges: Sequence[tuple[float, float]],
        knn_devices: Sequence[str] = ("cpu",),
        knn_chunk_rows: int = 65536,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        # Queried by the inherited compute_novelty() and index_of().
        self._cur_kd_tree = TorchKnn(
            self.measure_dim,
            lambda idx: self._store.retrieve(idx, "measures")[1],
            devices=knn_devices,
            chunk_rows=knn_chunk_rows,
        )

        ranges = np.asarray(measure_ranges, dtype=np.float64)
        if ranges.shape != (self.measure_dim, 2):
            raise ValueError(
                f"measure_ranges must have shape ({self.measure_dim}, 2), "
                f"got {ranges.shape}"
            )
        if np.any(ranges[:, 0] >= ranges[:, 1]):
            raise ValueError("Each measure range must satisfy min < max.")

        self._lower_bounds = np.ascontiguousarray(ranges[:, 0])
        self._upper_bounds = np.ascontiguousarray(ranges[:, 1])

    @property
    def lower_bounds(self) -> np.ndarray:
        """(measure_dim,) lower bounds of the measure space (metadata only)."""
        return self._lower_bounds

    @property
    def upper_bounds(self) -> np.ndarray:
        """(measure_dim,) upper bounds of the measure space (metadata only)."""
        return self._upper_bounds

    def clear(self) -> None:
        super().clear()
        self._cur_kd_tree.clear()

    def add(self, solution, objective, measures, **fields) -> dict[str, np.ndarray]:
        """``ProximityArchive.add`` without the KD-tree rebuild (same ``add_info``)."""
        if objective is None:
            if self.local_competition:
                raise ValueError("local competition requires objectives in add().")
            objective = np.zeros(len(solution), dtype=self.dtypes["objective"])
        data = validate_batch(
            self,
            {"solution": solution, "objective": objective, "measures": measures, **fields},
        )
        objective, measures = data["objective"], data["measures"]

        add_info: dict[str, np.ndarray] = {}
        if self.local_competition:
            novelty, add_info["local_competition"] = self.compute_novelty(
                measures, local_competition=objective
            )
        else:
            novelty = self.compute_novelty(measures)
        novel = novelty >= self.novelty_threshold
        n_novel = int(np.sum(novel))
        add_info["novelty"] = novelty
        add_info["status"] = np.where(novel, 2, 0).astype(np.int32)

        # Novel solutions are appended: batch rows `rows` go to archive slots `slots`.
        rows = np.flatnonzero(novel)
        slots = np.arange(len(self), len(self) + n_novel)
        objective_sum = self._objective_sum + np.sum(objective[rows])

        if self.local_competition:
            # The others replace their nearest elite if they beat its objective.
            add_info["value"] = objective.copy()
            rest = np.flatnonzero(~novel)
            if len(rest) > 0:
                nearest = self.index_of(measures[rest])
                gain = objective[rest] - self._store.retrieve(nearest, "objective")[1]
                better = gain > 0
                add_info["value"][rest] = gain
                add_info["status"][rest] = better

                # Best challenger per elite; the first in the batch wins ties.
                rest, nearest, gain = rest[better], nearest[better], gain[better]
                order = np.lexsort((-objective[rest], nearest))
                replaced, first = np.unique(nearest[order], return_index=True)
                winners = order[first]
                rows = np.concatenate((rest[winners], rows))
                slots = np.concatenate((replaced, slots))
                objective_sum = objective_sum + np.sum(gain[winners])

        if len(rows) > 0:
            self._maybe_resize(len(self) + n_novel)
            self._store.add(slots, {name: arr[rows] for name, arr in data.items()})
            self._cur_kd_tree.write(slots, measures[rows])
            self._stats_update(objective_sum, slots[np.argmax(objective[rows])])

        if getattr(self, "_threshold_decay_rate", None) is not None:  # pyribs >= 0.12
            self._maybe_update_threshold(n_novel)
        return add_info
