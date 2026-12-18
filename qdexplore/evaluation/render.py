"""Batch render + embed + measure engine for ``qd_explore``.

``RenderEngine`` turns a batch of raw parameter vectors into PCA measures and
per-render quality measurements: a multiprocessing Dexed render pool (LUFS via
pyloudnorm in the workers), the GPU audio embedder, the PCA projection, and
median F0 via batched torchcrepe.

**No hard gates.** Every rendered candidate is embedded (even silent ones); the
caller decides what to do with the measurements. This is required by the QD
design where silence/out-of-range simply yields low *soft* quality rather than a
rejection.
"""

from __future__ import annotations

import multiprocessing
import os
import time
import warnings
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.decomposition import PCA

from qdexplore.params import ParamPostprocessor
from qdexplore.synth import PresetHelper, PresetRenderer, make_preset_renderer

warnings.filterwarnings("ignore", message=".*stft with return_complex.*")
warnings.filterwarnings("ignore", message=".*torch.cuda.amp.autocast.*")


# ===================================================================
# Multiprocessing render + measurement workers
# ===================================================================

_worker_renderer: PresetRenderer | None = None
_worker_state: dict = {}


def _init_render_worker(
    synth_path: str,
    sample_rate: int,
    render_duration: float,
    excl_param_idx: list[int],
    excl_param_val: list[float],
    midi_note: int,
    midi_velocity: int,
    midi_duration: float,
    compute_quality: bool,
) -> None:
    global _worker_renderer, _worker_state
    _worker_renderer = make_preset_renderer(
        synth_path, sample_rate, render_duration, excl_param_idx, excl_param_val,
        midi_note, midi_velocity, midi_duration,
    )
    # One BS.1770 meter per worker regardless of compute_quality — LUFS is
    # cheap (~1 ms/clip) and used for the audibility flag in all modes.
    import pyloudnorm

    _worker_state = {
        "sample_rate": int(sample_rate),
        "compute_quality": bool(compute_quality),
        "loudness_meter": pyloudnorm.Meter(int(sample_rate)),
    }


def _render_eval_one(args: tuple) -> tuple[np.ndarray, float, float, float]:
    """Render one preset and measure it.

    Returns ``(audio, rms, peak_dbfs, lufs)``.

    ``lufs`` is ``nan`` when quality measurement is disabled (pure novelty
    search) or the meter fails, and ``-inf`` for silence (pyloudnorm's
    convention). Pitch is NOT measured here — it runs as one batched
    torchcrepe GPU call in the main process (see ``RenderEngine.evaluate``).
    No gating happens here.
    """
    param_idx, param_values = args
    _worker_renderer.set_parameters(param_idx, param_values)
    audio = _worker_renderer.render_note()  # (1, n_samples)

    from qdexplore.evaluation.quality import integrated_loudness_lufs, peak_to_dbfs

    rms = float(np.sqrt(np.mean(audio ** 2)))
    peak_dbfs = peak_to_dbfs(float(np.max(np.abs(audio))))
    lufs = integrated_loudness_lufs(audio, _worker_state["loudness_meter"])

    return audio, rms, peak_dbfs, lufs


@dataclass
class EvalResult:
    """Output of ``RenderEngine.evaluate`` for a batch of raw param vectors."""

    measures: np.ndarray        # (B, n_pca_dims) PCA-projected embeddings
    rms: np.ndarray             # (B,)
    peak_dbfs: np.ndarray       # (B,) peak amplitude in dBFS
    audible: np.ndarray         # (B,) bool — peak dBFS >= audible threshold
    lufs: np.ndarray            # (B,) integrated loudness; nan if quality disabled
    pitch_hz: np.ndarray        # (B,) torchcrepe median voiced F0; nan if quality disabled
    embeddings: np.ndarray      # (B, D_fe) raw feature-extractor embeddings
    render_presets: np.ndarray  # (B, n_params) postprocessed vectors actually rendered
    render_s: float = 0.0       # wall time in the multiprocessing render pool
    feature_s: float = 0.0      # wall time in audio_fe forward + PCA transform
    pitch_s: float = 0.0        # wall time in the batched torchcrepe call


class RenderEngine:
    """Owns the render pool, the GPU embedder, and the PCA projector."""

    def __init__(
        self,
        *,
        cfg: dict,
        preset_helper: PresetHelper,
        postprocessor: ParamPostprocessor,
        pca: PCA,
        audio_fe: torch.nn.Module,
        device: str,
        n_workers: int,
        sample_rate: int,
        render_duration: float,
        midi_note: int,
        midi_velocity: int,
        midi_duration: float,
        compute_quality: bool,
        quality_cfg=None,
        audible_lufs_threshold: float = -55.0,
    ) -> None:
        self.preset_helper = preset_helper
        self.postprocessor = postprocessor
        self.pca = pca
        self.audio_fe = audio_fe
        self.device = device
        self.sample_rate = sample_rate
        self.compute_quality = compute_quality
        self.audible_lufs_threshold = float(audible_lufs_threshold)
        self._param_idx = preset_helper.used_parameters_absolute_idx
        self._fe_dim = int(audio_fe.out_features)
        from qdexplore.evaluation.quality import QualityConfig

        self.quality_cfg = quality_cfg if quality_cfg is not None else QualityConfig()

        # Batched GPU pitch; only loaded when quality is in use so ns/dds runs
        # never import torchcrepe. Multi-GPU: a persistent pool of spawned
        # workers (one per spare device) that runs overlapped with the CLAP
        # forward; otherwise an in-process estimator on the main device.
        self.pitch_estimator = None
        self.pitch_pool = None
        if compute_quality:
            from qdexplore.evaluation.pitch import (
                CrepePitchEstimator,
                CrepePitchPool,
                resolve_crepe_devices,
            )
            qcfg = self.quality_cfg
            crepe_kwargs = dict(
                render_sample_rate=sample_rate,
                model=qcfg.crepe_model,
                hop_ms=qcfg.crepe_hop_ms,
                fmin=qcfg.crepe_fmin,
                fmax=qcfg.crepe_fmax,
                decoder=qcfg.crepe_decoder,
                batch_rows=qcfg.crepe_batch_rows,
                periodicity_threshold=qcfg.crepe_periodicity_threshold,
            )
            pool_devices = resolve_crepe_devices(qcfg.crepe_devices, device)
            if pool_devices:
                print(f"Pitch (torchcrepe): pool on {', '.join(pool_devices)}")
                self.pitch_pool = CrepePitchPool(pool_devices, **crepe_kwargs)
            else:
                print(f"Pitch (torchcrepe): in-process on {device}")
                self.pitch_estimator = CrepePitchEstimator(
                    device=device, **crepe_kwargs,
                )

        self.pool = multiprocessing.Pool(
            processes=n_workers,
            initializer=_init_render_worker,
            initargs=(
                os.environ["DEXED_PATH"],
                sample_rate,
                render_duration,
                preset_helper.excl_parameters_idx,
                preset_helper.excl_parameters_val,
                midi_note,
                midi_velocity,
                midi_duration,
                compute_quality,
            ),
        )

    def evaluate(self, solutions: np.ndarray) -> EvalResult:
        n = len(solutions)
        all_params = self.postprocessor(solutions)
        work = [(self._param_idx, all_params[i].tolist()) for i in range(n)]

        t0 = time.time()
        results = self.pool.map(_render_eval_one, work)
        render_s = time.time() - t0

        audio_list = [r[0] for r in results]
        rms = np.asarray([r[1] for r in results], dtype=np.float64)
        peak_dbfs = np.asarray([r[2] for r in results], dtype=np.float64)
        lufs = np.asarray([r[3] for r in results], dtype=np.float64)

        from qdexplore.evaluation.quality import audible_by_lufs

        audible = audible_by_lufs(lufs, self.audible_lufs_threshold)

        audio_np = np.ascontiguousarray(
            np.stack(audio_list, axis=0), dtype=np.float32,
        )
        # DawDreamer returns (1, T) per clip -> (B, 1, T) when stacked.
        if audio_np.ndim == 3:
            audio_np = (
                audio_np[:, 0, :]
                if audio_np.shape[1] == 1
                else audio_np.mean(axis=1)
            )

        # Kick off pitch on the pool GPUs *before* the CLAP forward so both
        # run concurrently; collect() below then blocks only on the remainder.
        if self.pitch_pool is not None:
            self.pitch_pool.submit(audio_np)

        t0 = time.time()
        # Keep audio on CPU; ClapAudioFe uploads one forward-chunk at a time.
        audio_batch = torch.from_numpy(audio_np)
        with torch.no_grad():
            embeddings = self.audio_fe(audio_batch).numpy()
        measures = self.pca.transform(embeddings)
        feature_s = time.time() - t0
        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

        pitch = np.full(n, np.nan, dtype=np.float64)
        pitch_s = 0.0
        if self.pitch_pool is not None:
            t0 = time.time()
            pitch = self.pitch_pool.collect()
            pitch_s = time.time() - t0  # only the visible (post-CLAP) wait
        elif self.pitch_estimator is not None:
            # Single-device fallback: batched torchcrepe on GPU.
            t0 = time.time()
            pitch = self.pitch_estimator(audio_batch.to(self.device))
            pitch_s = time.time() - t0
        del audio_batch

        return EvalResult(
            measures=np.asarray(measures, dtype=np.float64),
            rms=rms,
            peak_dbfs=peak_dbfs,
            audible=audible,
            lufs=lufs,
            pitch_hz=pitch,
            embeddings=np.asarray(embeddings, dtype=np.float32),
            render_presets=np.asarray(all_params, dtype=np.float32),
            render_s=render_s,
            feature_s=feature_s,
            pitch_s=pitch_s,
        )

    def close(self) -> None:
        """Stop the pools. Call *after* archives are persisted (terminate()
        can block on stuck DawDreamer renders)."""
        if self.pitch_pool is not None:
            try:
                self.pitch_pool.close()
            except Exception:
                pass
        try:
            self.pool.terminate()
            self.pool.join()
        except Exception:
            pass
