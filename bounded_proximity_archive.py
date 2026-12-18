"""``ProximityArchive`` subclass that carries measure-space bounds.

``RandomDirectionRanker`` / ``TwoStageRandomDirectionRanker`` scale their random
direction by ``archive.upper_bounds - archive.lower_bounds``, which the stock
``ProximityArchive`` does not provide (it tessellates an unbounded measure
space). This subclass attaches the per-dimension ``(min, max)`` ranges computed
from the PCA seed embeddings (``get_or_train_pca``) purely as metadata:

* the bounds are **only** read by the random-direction rankers;
* adds / novelty computation / storage are unchanged — solutions whose measures
  fall outside the ranges are still inserted normally.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ribs.archives import ProximityArchive


class BoundedProximityArchive(ProximityArchive):
    """A ``ProximityArchive`` exposing ``lower_bounds`` / ``upper_bounds``.

    Args:
        measure_ranges: Sequence of ``measure_dim`` ``(min, max)`` pairs, one per
            measure dimension (from PCA ``measure_ranges``).
        **kwargs: Forwarded verbatim to :class:`ribs.archives.ProximityArchive`.
    """

    def __init__(
        self,
        *,
        measure_ranges: Sequence[tuple[float, float]],
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)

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
