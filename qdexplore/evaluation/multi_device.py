"""Data-parallel audio embedding over several GPUs (``audio_fe.devices``).

``MultiDeviceFe`` holds one resident replica of an audio feature extractor
(``ClapAudioFe`` / ``Clap2AudioFe``) per device. ``forward`` splits the batch into
contiguous row shards, one per device, runs the replicas concurrently in a thread
pool, and concatenates the results in the original row order.

Threads (not processes) are enough here: PyTorch releases the GIL inside CUDA
kernels and copies, every replica lives on its own device, and the audio never has
to be pickled across a process boundary. Each replica still chunks its own shard by
its ``forward_chunk_size``, and on CUDA OOM that chunk size is halved and the shard
retried (and remembered), like ``CrepePitchEstimator`` does for ``crepe_batch_rows``.
"""

from __future__ import annotations

import contextlib
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch import nn


def _normalize_device(tok: str) -> str:
    """``"1"`` -> ``"cuda:1"``; ``"cuda:1"`` / ``"cpu"`` / ``"mps"`` pass through."""
    tok = str(tok).strip()
    if tok.isdigit():
        return f"cuda:{tok}"
    return tok


def resolve_fe_devices(spec, main_device: str) -> list[str]:
    """Resolve ``audio_fe.devices`` into the list of devices that get a replica.

    * ``null`` / ``"main"`` / absent: ``[main_device]`` (single device, no wrapper).
    * ``"auto"``: every visible CUDA device; ``[main_device]`` without CUDA.
    * explicit (``"0,1,2"``, ``"cuda:0,cuda:3"``, a YAML list): as given, except
      CUDA indices beyond ``torch.cuda.device_count()`` are dropped with a warning.
    """
    if spec is None or str(spec).strip().lower() in ("", "main", "none", "null"):
        return [str(main_device)]
    if isinstance(spec, str) and spec.strip().lower() == "auto":
        if not torch.cuda.is_available() or not str(main_device).startswith("cuda"):
            return [str(main_device)]
        return [f"cuda:{i}" for i in range(torch.cuda.device_count())]

    toks = spec if isinstance(spec, (list, tuple)) else str(spec).split(",")
    n_cuda = torch.cuda.device_count() if torch.cuda.is_available() else 0
    devices: list[str] = []
    for tok in toks:
        if not str(tok).strip():
            continue
        dev = _normalize_device(tok)
        if dev.startswith("cuda") and (torch.device(dev).index or 0) >= n_cuda:
            warnings.warn(
                f"audio_fe.devices: dropping {dev!r}; only {n_cuda} CUDA device(s) visible.",
                stacklevel=2,
            )
            continue
        devices.append(dev)
    return devices or [str(main_device)]


def _device_ctx(device: str):
    return torch.cuda.device(device) if device.startswith("cuda") else contextlib.nullcontext()


class MultiDeviceFe(nn.Module):
    """Run one feature-extractor replica per device on row shards of each batch.

    Replicas must expose ``out_features`` and a mutable ``_forward_chunk_size``,
    and already be on their device. ``forward`` returns a CPU float32 tensor.
    """

    def __init__(self, replicas: list[nn.Module], devices: list[str]) -> None:
        super().__init__()
        if len(replicas) != len(devices) or not replicas:
            raise ValueError("need one replica per device")
        self.replicas = nn.ModuleList(replicas)
        self.devices = [str(d) for d in devices]
        self.out_features = int(replicas[0].out_features)
        for r in replicas:
            # A per-chunk torch.cuda.empty_cache() from one thread frees (and syncs)
            # the caching allocator of every device; do it once per batch instead.
            r._empty_cache = False
        self._executor = ThreadPoolExecutor(
            max_workers=len(replicas), thread_name_prefix="audio-fe"
        )

    @property
    def preferred_batch_size(self) -> int:
        """Rows that fill every replica's chunk exactly once."""
        return int(sum(r._forward_chunk_size for r in self.replicas))

    def to(self, *args, **kwargs):  # replicas are pinned to their own devices
        return self

    def _run_shard(self, i: int, shard: torch.Tensor) -> torch.Tensor:
        replica, device = self.replicas[i], self.devices[i]
        with _device_ctx(device):
            while True:
                try:
                    return replica(shard)
                except torch.cuda.OutOfMemoryError:
                    chunk = int(replica._forward_chunk_size)
                    if chunk <= 1:
                        raise
                    replica._forward_chunk_size = max(1, chunk // 2)
                    torch.cuda.empty_cache()
                    warnings.warn(
                        f"audio_fe OOM on {device}; retrying with forward chunk "
                        f"{replica._forward_chunk_size} (was {chunk}).",
                        stacklevel=2,
                    )

    @torch.no_grad()
    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        n = int(audio.shape[0])
        bounds = np.linspace(0, n, len(self.replicas) + 1).round().astype(int)
        futures = [
            self._executor.submit(self._run_shard, i, audio[lo:hi])
            for i, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:]))
            if hi > lo
        ]
        out = torch.cat([f.result() for f in futures], dim=0).float()
        if torch.cuda.is_available() and any(d.startswith("cuda") for d in self.devices):
            torch.cuda.empty_cache()
        return out
