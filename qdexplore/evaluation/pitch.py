"""Batched GPU median-F0 estimation via torchcrepe for ``qd_explore.py``.

Ports the cross-file batching approach validated in
``timbre/pitch_experiment/run_pitch_experiment.py``: every render in an
iteration shares the same length (fixed ``render_duration``), so the whole
batch is stacked as one ``(n_files, time)`` tensor, resampled to CREPE's
native 16 kHz in ONE batched GPU call, and pushed through ONE
``torchcrepe.predict()`` call. torchcrepe unfolds frames per row and flattens
the file axis and frame axis together before the CNN, so this is genuine
cross-file GPU batching, not a Python loop over files.

Two torchcrepe quirks handled here (both discovered in the pitch experiment):

* torchcrepe's own ``resample()`` helper hardcodes ``.squeeze(0)`` and only
  supports a single-row ``(1, time)`` input — it crashes on a multi-file
  batch. We resample ourselves (``torchaudio.transforms.Resample``, a strided
  conv1d that trivially vectorizes over the batch dim) and pass
  ``sample_rate=16000`` so ``predict()`` skips its internal resample path.

* torchcrepe's ``batch_size`` counts frames of a SINGLE row: ``preprocess()``
  computes ``total_frames`` from ``audio.size(1)`` alone, then the
  ``unfold``+``reshape`` multiplies each chunk by ``n_files`` before the CNN.
  Passing a row budget straight through silently multiplies it by ``n_files``
  and can blow GPU memory by 100-1000x. We divide by ``n_files`` to keep the
  real per-forward-pass row count bounded at ``batch_rows``.

Multi-GPU: ``CrepePitchPool`` shards each iteration's batch round-robin
across several devices (as ``run_torchcrepe_population_multi_gpu`` does in
the pitch experiment), but with PERSISTENT spawned worker processes — one per
GPU, each holding a resident ``CrepePitchEstimator`` — because qd_explore
calls this hundreds of times and reloading the CREPE model per call would be
wasted work. Workers are fed via queues; ``submit()`` returns immediately so
the main process can run the CLAP forward on its own GPU while pitch computes
on the others.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import warnings

import numpy as np
import torch

# CREPE's native sample rate; predict() only skips its (batch-incompatible)
# internal resample when the input is already at this rate.
CREPE_SAMPLE_RATE_HZ = 16_000


class CrepePitchEstimator:
    """Median voiced framewise F0 per render, batched on one device.

    ``__call__(Tensor[N, T] @ render_sample_rate) -> np.ndarray[N] float64``
    with ``nan`` where a clip has no voiced frames (periodicity below
    threshold everywhere — e.g. silence or noise).
    """

    def __init__(
        self,
        *,
        render_sample_rate: int,
        device: str,
        model: str = "full",
        hop_ms: float = 8.0,
        fmin: float = 50.0,
        fmax: float = 2006.0,
        decoder: str = "argmax",
        batch_rows: int = 4096,
        periodicity_threshold: float = 0.21,
    ) -> None:
        import torchcrepe

        self._torchcrepe = torchcrepe
        self._render_sr = int(render_sample_rate)
        self._device = str(device)
        self._model = str(model)
        self._hop_length = max(1, int(round(CREPE_SAMPLE_RATE_HZ * float(hop_ms) / 1000.0)))
        self._fmin = float(fmin)
        # CREPE's 360 pitch bins only span ~32.7 Hz to torchcrepe.MAX_FMAX
        # (~2006 Hz); higher fmax values are structurally meaningless.
        self._fmax = min(float(fmax), float(torchcrepe.MAX_FMAX))
        self._batch_rows = max(1, int(batch_rows))
        self._periodicity_threshold = float(periodicity_threshold)

        decoder_map = {
            "argmax": torchcrepe.decode.argmax,
            "weighted_argmax": torchcrepe.decode.weighted_argmax,
            "viterbi": torchcrepe.decode.viterbi,
        }
        if decoder not in decoder_map:
            raise ValueError(
                f"Unknown crepe decoder {decoder!r}; expected one of {sorted(decoder_map)}."
            )
        self._decoder = decoder_map[decoder]

        if self._render_sr != CREPE_SAMPLE_RATE_HZ:
            import torchaudio

            self._resampler = torchaudio.transforms.Resample(
                orig_freq=self._render_sr, new_freq=CREPE_SAMPLE_RATE_HZ
            ).to(self._device)
        else:
            self._resampler = None

    @torch.no_grad()
    def __call__(self, audio: torch.Tensor) -> np.ndarray:
        """Estimate median voiced F0 for a batch of mono waveforms.

        Args:
            audio: ``(N, T)`` or ``(N, 1, T)`` float32 tensor at
                ``render_sample_rate``.

        Returns:
            ``(N,)`` float64 array of median voiced F0 in Hz (``nan`` where no
            voiced frames).
        """
        if audio.ndim == 3:
            audio = audio.squeeze(1)
        audio = audio.to(self._device)

        if self._resampler is not None:
            audio = self._resampler(audio)

        n_files = audio.shape[0]
        frames_per_chunk = max(1, self._batch_rows // max(1, n_files))

        # CREPE "full" peaks at ~2.5 MB of live activations per CNN row (first
        # conv output + batchnorm + non-inplace ReLU coexist), so per-forward
        # memory is roughly 2.5 * frames_per_chunk * n_files MB. If a
        # configured batch_rows overshoots the device, halve the chunk and
        # retry instead of killing a multi-hour run; remember the shrunken
        # value so later iterations don't re-trigger the OOM dance.
        while True:
            try:
                pitch, periodicity = self._torchcrepe.predict(
                    audio,
                    CREPE_SAMPLE_RATE_HZ,
                    self._hop_length,
                    self._fmin,
                    self._fmax,
                    self._model,
                    decoder=self._decoder,
                    batch_size=frames_per_chunk,
                    device=self._device,
                    return_periodicity=True,
                    pad=True,
                )
                break
            except torch.cuda.OutOfMemoryError:
                if frames_per_chunk <= 1:
                    raise  # even 1 frame/file/chunk doesn't fit; nothing left to shrink
                frames_per_chunk = max(1, frames_per_chunk // 2)
                self._batch_rows = frames_per_chunk * max(1, n_files)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                warnings.warn(
                    f"torchcrepe OOM on {self._device}; retrying with "
                    f"batch_rows={self._batch_rows} "
                    f"({frames_per_chunk} frame(s)/file/chunk x {n_files} files).",
                    stacklevel=2,
                )

        pitch_np = pitch.detach().cpu().numpy().astype(np.float64)
        periodicity_np = periodicity.detach().cpu().numpy().astype(np.float64)
        voiced = (
            (periodicity_np >= self._periodicity_threshold)
            & (pitch_np >= self._fmin)
            & (pitch_np <= self._fmax)
        )

        medians = np.full(n_files, np.nan, dtype=np.float64)
        for i in range(n_files):
            row = pitch_np[i][voiced[i]]
            if row.size:
                medians[i] = float(np.median(row))
        return medians


# ===================================================================
# Multi-GPU pool
# ===================================================================

def _normalize_device(tok: str) -> str:
    """Accepts a bare GPU index ("1"), a full torch device string ("cuda:1"),
    or "cpu", and returns a torch device string."""
    tok = tok.strip()
    if tok == "cpu" or tok.startswith("cuda"):
        return tok
    return f"cuda:{tok}"


def resolve_crepe_devices(spec: str | None, main_device: str) -> list[str]:
    """Resolve the ``crepe_devices`` config value into a list of pool devices.

    Returns ``[]`` when pitch should run in-process on ``main_device`` (the
    single-device path): explicit ``None``/"main", or "auto" with no spare
    GPU to give the pool.

    * ``"auto"``: every visible CUDA device except the main (CLAP) one.
    * ``"all"``: every visible CUDA device, the main one included (for when CLAP
      itself is spread over all GPUs via ``audio_fe.devices``).
    * explicit list (``"1,2"`` / ``"cuda:1,cuda:2"`` / ``"cpu,cpu"``): taken
      as-is, except CUDA indices beyond ``torch.cuda.device_count()`` are
      dropped with a warning rather than crashing the run.
    """
    if spec is None or str(spec).strip().lower() in ("", "main", "none", "null"):
        return []

    spec = str(spec).strip()
    if spec.lower() == "all":
        if not torch.cuda.is_available():
            return []
        return [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    if spec.lower() == "auto":
        if not torch.cuda.is_available():
            return []
        main_idx = None
        if str(main_device).startswith("cuda"):
            main_idx = torch.device(main_device).index or 0
        devices = [
            f"cuda:{i}" for i in range(torch.cuda.device_count()) if i != main_idx
        ]
        return devices

    n_cuda = torch.cuda.device_count()
    devices: list[str] = []
    for tok in spec.split(","):
        if not tok.strip():
            continue
        dev = _normalize_device(tok)
        if dev.startswith("cuda"):
            idx = torch.device(dev).index or 0
            if idx >= n_cuda:
                warnings.warn(
                    f"crepe_devices: dropping {dev!r} — only {n_cuda} CUDA "
                    f"device(s) visible.",
                    stacklevel=2,
                )
                continue
        devices.append(dev)
    return devices


def _pitch_worker_main(
    worker_idx: int,
    device: str,
    params: dict,
    in_q: "mp.Queue",
    out_q: "mp.Queue",
) -> None:
    """Entry point of one spawned pool worker: build a resident estimator on
    ``device``, ack readiness, then serve ``(job_id, audio_shard)`` jobs until
    a ``None`` sentinel arrives."""
    try:
        estimator = CrepePitchEstimator(device=device, **params)
        # Warm the model weights onto the device now so the first submit()
        # doesn't pay the load; torchcrepe loads lazily inside infer().
        estimator(torch.zeros(1, params["render_sample_rate"], dtype=torch.float32))
        out_q.put(("ready", worker_idx, None))
    except Exception as exc:  # noqa: BLE001 — must cross the process boundary
        out_q.put(("error", worker_idx, f"init on {device}: {exc!r}"))
        return

    while True:
        job = in_q.get()
        if job is None:
            return
        job_id, shard = job
        try:
            medians = estimator(torch.from_numpy(shard))
            out_q.put(("result", worker_idx, (job_id, medians)))
        except Exception as exc:  # noqa: BLE001
            out_q.put(("error", worker_idx, f"job {job_id} on {device}: {exc!r}"))


class CrepePitchPool:
    """Persistent multi-device torchcrepe pool.

    One spawned process per device, each holding its own
    :class:`CrepePitchEstimator`. Spawn (not fork) is required: the parent
    has already initialized CUDA for CLAP, and forked children cannot safely
    create their own CUDA contexts.

    Usage per iteration::

        pool.submit(audio_np)   # (B, T) float32 @ render_sr; returns at once
        ... run CLAP forward on the main GPU ...
        pitch = pool.collect()  # (B,) float64 medians, original row order
    """

    def __init__(
        self,
        devices: list[str],
        *,
        render_sample_rate: int,
        model: str = "full",
        hop_ms: float = 8.0,
        fmin: float = 50.0,
        fmax: float = 2006.0,
        decoder: str = "argmax",
        batch_rows: int = 4096,
        periodicity_threshold: float = 0.21,
        start_timeout_s: float = 600.0,
    ) -> None:
        if not devices:
            raise ValueError("CrepePitchPool needs at least one device.")
        self._devices = list(devices)
        self._n = len(self._devices)
        self._pending: tuple[int, int, list[int]] | None = None
        self._job_counter = 0

        params = dict(
            render_sample_rate=int(render_sample_rate),
            model=str(model),
            hop_ms=float(hop_ms),
            fmin=float(fmin),
            fmax=float(fmax),
            decoder=str(decoder),
            batch_rows=int(batch_rows),
            periodicity_threshold=float(periodicity_threshold),
        )

        # Inherited by the spawned workers (setdefault: an explicit user value
        # wins). The large per-chunk activations plus torchcrepe's per-chunk
        # cat make the workers fragmentation-prone; expandable segments let
        # the allocator reuse reserved-but-unallocated VRAM across shapes.
        os.environ.setdefault(
            "PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"
        )

        ctx = mp.get_context("spawn")
        self._in_qs = [ctx.Queue() for _ in self._devices]
        self._out_q = ctx.Queue()
        self._procs = [
            ctx.Process(
                target=_pitch_worker_main,
                args=(i, dev, params, in_q, self._out_q),
                daemon=True,
            )
            for i, (dev, in_q) in enumerate(zip(self._devices, self._in_qs))
        ]
        for p in self._procs:
            p.start()

        # Surface init failures (bad device, OOM, missing torchcrepe in a
        # worker, ...) here rather than as a hang on the first collect().
        for _ in range(self._n):
            kind, idx, payload = self._out_q.get(timeout=start_timeout_s)
            if kind == "error":
                self.close()
                raise RuntimeError(f"crepe pitch worker {idx} failed: {payload}")

    def submit(self, audio_np: np.ndarray) -> None:
        """Shard ``(B, T)`` float32 audio round-robin to the workers."""
        if self._pending is not None:
            raise RuntimeError("CrepePitchPool.submit() called with a job pending.")
        audio_np = np.ascontiguousarray(audio_np, dtype=np.float32)
        self._job_counter += 1
        sent: list[int] = []
        for i, in_q in enumerate(self._in_qs):
            shard = np.ascontiguousarray(audio_np[i :: self._n])
            if shard.shape[0] == 0:
                continue  # batch smaller than the pool
            in_q.put((self._job_counter, shard))
            sent.append(i)
        self._pending = (self._job_counter, audio_np.shape[0], sent)

    def collect(self) -> np.ndarray:
        """Block until every shard of the pending job returns; reassemble."""
        if self._pending is None:
            raise RuntimeError("CrepePitchPool.collect() called without submit().")
        job_id, batch_size, sent = self._pending
        self._pending = None

        out = np.full(batch_size, np.nan, dtype=np.float64)
        remaining = set(sent)
        while remaining:
            kind, idx, payload = self._out_q.get()
            if kind == "error":
                raise RuntimeError(f"crepe pitch worker {idx} failed: {payload}")
            result_job_id, medians = payload
            if result_job_id != job_id:
                continue  # stale result from an aborted earlier job
            out[idx :: self._n] = medians
            remaining.discard(idx)
        return out

    def close(self) -> None:
        for in_q in self._in_qs:
            try:
                in_q.put(None)
            except Exception:
                pass
        for p in self._procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
