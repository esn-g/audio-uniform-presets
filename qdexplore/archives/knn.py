"""Exact brute-force k-NN on the GPU, a stand-in for ``scipy.spatial.KDTree``.

``ProximityArchive`` answers novelty queries with a single-threaded KD-tree and
rebuilds that tree after every add. At ~32 measure dims a KD-tree prunes next to
nothing, so ``tell`` grows linearly with the archive (about 155 s per iteration at
780k elites). ``TorchKnn`` does the same exhaustive search as chunked matrix
products, and appending rows needs no rebuild.

Precision: the scan runs in float32 (GTX 10xx cards have 1/32 float64 throughput)
and only shortlists ``k + MARGIN`` rows. Their distances are then recomputed in
float64 from the archive's own measures, so the returned distances are as exact as
the KD-tree's. Only the choice between (near-)equidistant neighbours can differ.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

#: Extra rows shortlisted by the float32 scan before the float64 re-ranking.
MARGIN = 17


class _Shard:
    """A full copy of the stored rows on one device.

    Rows live in fixed-size blocks, so growing never copies them or needs room for a
    second copy (which matters for 512-d measures, ~2 GB per million rows).
    """

    def __init__(self, dim: int, device: str, chunk_rows: int) -> None:
        self.device = torch.device(device)
        self.chunk_rows = chunk_rows
        self._dim = dim
        self._block_rows = chunk_rows
        self._blocks: list[tuple[torch.Tensor, torch.Tensor]] = []  # (rows, squared norms)

    def write(self, indices: np.ndarray, rows: np.ndarray, n_new: int) -> None:
        size = self._block_rows
        while len(self._blocks) * size < n_new:
            self._blocks.append((
                torch.empty((size, self._dim), dtype=torch.float32, device=self.device),
                torch.empty(size, dtype=torch.float32, device=self.device),
            ))
        idx = torch.as_tensor(indices, dtype=torch.int64, device=self.device)
        new = torch.from_numpy(np.array(rows, dtype=np.float32)).to(self.device)
        new_sq = new.square().sum(dim=1)
        block = idx // size
        for b in block.unique().tolist():
            here = block == b
            x, sq = self._blocks[b]
            x[idx[here] - b * size] = new[here]
            sq[idx[here] - b * size] = new_sq[here]

    def clear(self) -> None:
        self._blocks = []

    @torch.no_grad()
    def shortlist(self, queries: np.ndarray, k: int, n: int) -> np.ndarray:
        """Indices of the ``k`` nearest of the first ``n`` rows, unordered."""
        q = torch.from_numpy(np.array(queries, dtype=np.float32)).to(self.device)
        while True:
            try:
                return self._scan(q, k, n).cpu().numpy()
            except torch.cuda.OutOfMemoryError:
                if self.chunk_rows <= 1024:
                    raise
                self.chunk_rows //= 2
            # Outside the except block: the traceback would keep the tensors alive.
            torch.cuda.empty_cache()
            warnings.warn(
                f"k-NN OOM on {self.device}; retrying with {self.chunk_rows} rows per chunk.",
                stacklevel=2,
            )

    def _scan(self, q: torch.Tensor, k: int, n: int) -> torch.Tensor:
        best_d, best_i = [], []
        for b, (x, sq) in enumerate(self._blocks):
            start = b * self._block_rows
            n_here = min(self._block_rows, n - start)
            for lo in range(0, n_here, self.chunk_rows):
                hi = min(lo + self.chunk_rows, n_here)
                # ||q - x||^2 without ||q||^2, which is constant per query.
                d = torch.addmm(sq[lo:hi], q, x[lo:hi].T, alpha=-2.0)
                d, i = d.topk(min(k, hi - lo), dim=1, largest=False, sorted=False)
                best_d.append(d)
                best_i.append(i + start + lo)
        d, i = torch.cat(best_d, dim=1), torch.cat(best_i, dim=1)
        return i.gather(1, d.topk(k, dim=1, largest=False, sorted=False).indices)


class TorchKnn:
    """Growable exact k-NN index whose ``query`` follows ``KDTree.query``.

    Args:
        dim: Dimensionality of the rows.
        fetch: Maps an index array to the float64 rows at those indices (used to
            re-rank the shortlist, so no second host copy is kept here).
        devices: Every device holds all rows and answers an equal share of the
            queries. ``["cpu"]`` works too (multi-threaded by torch).
        chunk_rows: Stored rows scanned per step, and rows allocated at a time. A scan
            needs about ``4 bytes * queries * chunk_rows`` per device on top of the
            stored rows (``4 bytes * dim`` each); halved on CUDA OOM.
    """

    def __init__(
        self,
        dim: int,
        fetch: Callable[[np.ndarray], np.ndarray],
        *,
        devices: Sequence[str] = ("cpu",),
        chunk_rows: int = 65536,
    ) -> None:
        self._fetch = fetch
        self._shards = [_Shard(dim, d, int(chunk_rows)) for d in devices]
        self._pool = ThreadPoolExecutor(len(self._shards), thread_name_prefix="knn")
        self._n = 0

    def __len__(self) -> int:
        return self._n

    def clear(self) -> None:
        self._n = 0
        for shard in self._shards:
            shard.clear()

    def write(self, indices: np.ndarray, rows: np.ndarray) -> None:
        """Set ``rows`` at ``indices``; new indices must extend the index without gaps."""
        n_new = max(self._n, int(np.max(indices)) + 1)
        for shard in self._shards:
            shard.write(indices, rows, n_new)
        self._n = n_new

    def query(self, x: np.ndarray, k: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """Distances and indices of the ``k`` nearest rows, nearest first.

        Shapes are ``(n, k)``, or ``(n,)`` when ``k == 1``, as in ``KDTree.query``.
        """
        if not 1 <= k <= self._n:
            raise ValueError(f"k={k} must be between 1 and the {self._n} stored rows")
        x = np.asarray(x, dtype=np.float64)
        n_short = min(k + MARGIN, self._n)

        parts = [p for p in np.array_split(x, len(self._shards)) if len(p)]
        futures = [
            self._pool.submit(shard.shortlist, part, n_short, self._n)
            for shard, part in zip(self._shards, parts)
        ]
        short = [f.result() for f in futures] or [np.empty((0, n_short), dtype=np.int64)]
        # Sorted by index, so exact ties resolve to the oldest row on every device.
        indices = np.sort(np.concatenate(short), axis=1)

        rows = self._fetch(indices.ravel()).reshape(*indices.shape, x.shape[1])
        dists = np.sqrt(np.sum(np.square(rows - x[:, None, :]), axis=2))
        order = np.argsort(dists, axis=1, kind="stable")[:, :k]
        dists = np.take_along_axis(dists, order, axis=1)
        indices = np.take_along_axis(indices, order, axis=1)
        return (dists[:, 0], indices[:, 0]) if k == 1 else (dists, indices)
