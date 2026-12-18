"""Reusable, gate-free rendering + embedding core for ``qd_explore.py``.

Extracted and cleaned from the old ``lehman.py`` engine (removed; see git history):

  * ``lib/`` path + stub-package setup (so vendored ``utils.synth`` and
    ``models.audio.efficientat`` import without dragging in heavy optional models).
  * Audio feature extractor factory (``mn04`` | ``clap``).
  * PCA load/train + measure-range helpers.
  * ``ParamPostprocessor`` (clip continuous, snap discrete to nearest valid value).
  * ``ParamSpace`` describing the continuous/categorical layout for catCMA.
  * ``RenderEngine``: a multiprocessing render pool + GPU embedder + PCA projector
    that turns a batch of raw parameter vectors into PCA measures and per-render
    quality measurements (LUFS via pyloudnorm in workers, median F0 via batched
    torchcrepe on GPU).

**No hard gates.** Every rendered candidate is embedded (even silent ones); the
caller decides what to do with the measurements. This is required by the QD
design where silence/out-of-range simply yields low *soft* quality rather than a
rejection.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import sys
import time
import types
import warnings
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import torch

warnings.filterwarnings("ignore", message=".*stft with return_complex.*")
warnings.filterwarnings("ignore", message=".*torch.cuda.amp.autocast.*")

from sklearn.decomposition import PCA

# ---------------------------------------------------------------------------
# lib/ path + stub packages
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
LIB_DIR = SCRIPT_DIR / "lib"
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))
os.environ.setdefault("PROJECT_ROOT", str(SCRIPT_DIR))

for _pkg_name, _pkg_dir in [
    ("models", LIB_DIR / "models"),
    ("models.audio", LIB_DIR / "models" / "audio"),
]:
    if _pkg_name not in sys.modules:
        _stub = types.ModuleType(_pkg_name)
        _stub.__path__ = [str(_pkg_dir)]
        _stub.__package__ = _pkg_name
        sys.modules[_pkg_name] = _stub

from models.audio.efficientat.efficientat_wrapper import mn04  # noqa: E402
from utils.synth import PresetHelper, PresetRenderer  # noqa: E402


# ===================================================================
# Audio feature extractor factory
# ===================================================================

def build_audio_fe(cfg: dict, device: str, sample_rate: int) -> torch.nn.Module:
    """Instantiate the configured audio feature extractor (``mn04`` | ``clap``)."""
    fe_cfg = cfg.get("audio_fe", {}) or {}
    fe_type = fe_cfg.get("type", "mn04")

    if fe_type == "mn04":
        fe = mn04()
        fe.to(device)
        fe.eval()
        return fe

    if fe_type == "clap":
        from clap_audio_fe import ClapAudioFe

        ckpt = fe_cfg["clap_checkpoint"]
        ckpt_path = Path(ckpt) if Path(ckpt).is_absolute() else SCRIPT_DIR / ckpt
        fe = ClapAudioFe(
            checkpoint=str(ckpt_path),
            clap_sample_rate=int(fe_cfg.get("clap_sample_rate", 48_000)),
            enable_fusion=bool(fe_cfg.get("clap_enable_fusion", False)),
            render_sample_rate=sample_rate,
            forward_chunk_size=int(fe_cfg.get("clap_forward_chunk_size", 32)),
        )
        fe.to(device)
        fe.eval()
        return fe

    raise ValueError(f"Unknown audio_fe type: {fe_type!r}. Expected 'mn04' or 'clap'.")


# ===================================================================
# PCA utilities
# ===================================================================

def load_embeddings(paths: list[str]) -> np.ndarray:
    arrays = []
    for path in paths:
        emb = torch.load(path, map_location="cpu", weights_only=True).numpy()
        print(f"  {Path(path).parent.name}: {emb.shape}")
        arrays.append(emb)
    combined = np.concatenate(arrays, axis=0)
    print(f"  Combined: {combined.shape}")
    return combined


def train_pca(embeddings: np.ndarray, n_dims: int) -> PCA:
    pca = PCA(n_components=n_dims)
    pca.fit(embeddings)
    print(f"  Explained variance ratio: {pca.explained_variance_ratio_}")
    print(f"  Total explained variance: {pca.explained_variance_ratio_.sum():.4f}")
    return pca


def compute_measure_ranges(pca: PCA, embeddings: np.ndarray) -> list[tuple[float, float]]:
    projected = pca.transform(embeddings)
    span = projected.max(axis=0) - projected.min(axis=0)
    padding = 0.5 * span
    return list(zip(projected.min(axis=0) - padding, projected.max(axis=0) + padding))


def get_or_train_pca(
    pca_model_path: Path,
    embedding_paths: list[str],
    n_pca_dims: int,
) -> tuple[PCA, list[tuple[float, float]]]:
    """Load cached ``{pca, ranges}`` joblib, or train from seed embeddings + cache."""
    if pca_model_path.exists():
        print(f"Loading PCA from {pca_model_path}")
        cached = joblib.load(pca_model_path)
        if isinstance(cached, dict):
            return cached["pca"], cached["ranges"]
        print("  Legacy cache (no ranges), retraining...")

    print("Training PCA on seed embeddings...")
    embeddings = load_embeddings(embedding_paths)
    pca = train_pca(embeddings, n_pca_dims)
    ranges = compute_measure_ranges(pca, embeddings)
    pca_model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pca": pca, "ranges": ranges}, pca_model_path)
    print(f"PCA + ranges saved to {pca_model_path}")
    return pca, ranges


# ===================================================================
# Parameter post-processing + layout
# ===================================================================

class ParamPostprocessor:
    """Clip continuous params to their interval and snap discrete params to the
    nearest valid value. Operates on a single ``(n_params,)`` vector or a batch."""

    def __init__(self, preset_helper: PresetHelper):
        self.n_params = preset_helper.num_used_parameters
        continuous_idx, continuous_lo, continuous_hi = [], [], []
        discrete_idx, discrete_values = [], []

        for i, p in enumerate(preset_helper.used_parameters):
            if p.type == "num" and p.cardinality == -1:
                continuous_idx.append(i)
                continuous_lo.append(p.interval[0])
                continuous_hi.append(p.interval[1])
            else:
                discrete_idx.append(i)
                discrete_values.append(np.asarray(p.cat_values, dtype=np.float64))

        self.continuous_idx = np.asarray(continuous_idx, dtype=int)
        self.continuous_lo = np.asarray(continuous_lo)
        self.continuous_hi = np.asarray(continuous_hi)
        self.discrete_idx = np.asarray(discrete_idx, dtype=int)
        self.discrete_values = discrete_values

    def __call__(self, raw_params: np.ndarray) -> np.ndarray:
        out = np.clip(raw_params, 0.0, 1.0)
        if out.ndim == 1:
            out = out[np.newaxis, :]

        if len(self.continuous_idx):
            out[:, self.continuous_idx] = np.clip(
                out[:, self.continuous_idx], self.continuous_lo, self.continuous_hi
            )
        for idx, values in zip(self.discrete_idx, self.discrete_values):
            col = out[:, idx]
            nearest = np.argmin(np.abs(col[:, None] - values[None, :]), axis=1)
            out[:, idx] = values[nearest]

        return out.squeeze(axis=0) if raw_params.ndim == 1 else out


@dataclass
class ParamSpace:
    """Continuous/categorical layout of the used parameters, for catCMA.

    ``continuous_idx`` and ``discrete_idx`` are positions into the full
    ``n_params`` vector. ``cat_values[j]`` lists the valid values of the j-th
    discrete parameter (``discrete_idx[j]``); ``cat_num[j]`` is its cardinality.

    ``discrete_ordered[j]`` controls mutation: adjacent index step vs uniform
    random other value (see ``mutate_discrete``).
    """

    n_params: int
    continuous_idx: np.ndarray
    discrete_idx: np.ndarray
    cat_values: list[np.ndarray]
    continuous_lo: np.ndarray = None  # type: ignore[assignment]
    continuous_hi: np.ndarray = None  # type: ignore[assignment]
    discrete_ordered: list[bool] | None = None

    def __post_init__(self) -> None:
        if self.continuous_lo is None:
            self.continuous_lo = np.zeros(0, dtype=np.float64)
        if self.continuous_hi is None:
            self.continuous_hi = np.zeros(0, dtype=np.float64)
        if self.discrete_ordered is None:
            self.discrete_ordered = [True] * len(self.cat_values)

    @property
    def n_continuous(self) -> int:
        return int(self.continuous_idx.size)

    @property
    def n_categorical(self) -> int:
        return int(self.discrete_idx.size)

    @property
    def cat_num(self) -> np.ndarray:
        return np.asarray([len(v) for v in self.cat_values], dtype=np.int64)

    @classmethod
    def from_preset_helper(cls, preset_helper: PresetHelper) -> "ParamSpace":
        continuous_idx, continuous_lo, continuous_hi = [], [], []
        discrete_idx, cat_values, discrete_ordered = [], [], []
        for i, p in enumerate(preset_helper.used_parameters):
            if p.type == "num" and p.cardinality == -1:
                continuous_idx.append(i)
                continuous_lo.append(p.interval[0])
                continuous_hi.append(p.interval[1])
            else:
                discrete_idx.append(i)
                cat_values.append(np.asarray(p.cat_values, dtype=np.float64))
                if p.type == "cat":
                    discrete_ordered.append(False)
                else:
                    discrete_ordered.append(True)
        return cls(
            n_params=preset_helper.num_used_parameters,
            continuous_idx=np.asarray(continuous_idx, dtype=int),
            discrete_idx=np.asarray(discrete_idx, dtype=int),
            cat_values=cat_values,
            continuous_lo=np.asarray(continuous_lo, dtype=np.float64),
            continuous_hi=np.asarray(continuous_hi, dtype=np.float64),
            discrete_ordered=discrete_ordered,
        )


def sample_uniform_solutions(
    space: ParamSpace,
    rng: np.random.Generator,
    batch_size: int,
) -> np.ndarray:
    """Uniform i.i.d. samples over continuous dims and discrete ``cat_values``."""
    x = rng.uniform(0.0, 1.0, size=(batch_size, space.n_params))
    for j, idx in enumerate(space.discrete_idx):
        x[:, idx] = rng.choice(space.cat_values[j], size=batch_size)
    return x


def mutate_continuous(
    x: np.ndarray,
    space: ParamSpace,
    rng: np.random.Generator,
    sigma: float,
) -> None:
    """Add Gaussian noise to continuous params and clip to each interval."""
    if sigma <= 0 or space.n_continuous == 0:
        return
    cols = space.continuous_idx
    noise = rng.normal(0.0, sigma, size=(x.shape[0], cols.size))
    x[:, cols] = np.clip(
        x[:, cols] + noise,
        space.continuous_lo,
        space.continuous_hi,
    )


def mutate_discrete(
    x: np.ndarray,
    space: ParamSpace,
    rng: np.random.Generator,
    prob: float,
) -> None:
    """Mutate discrete params in-place with probability ``prob`` per param per row."""
    if prob <= 0 or space.n_categorical == 0:
        return
    batch_size = x.shape[0]
    for j, idx in enumerate(space.discrete_idx):
        mask = rng.random(batch_size) < prob
        if not np.any(mask):
            continue
        values = space.cat_values[j]
        n_val = len(values)
        parent_vals = x[mask, idx]
        parent_k = np.argmin(
            np.abs(parent_vals[:, None] - values[None, :]), axis=1
        )
        if space.discrete_ordered[j]:
            if n_val <= 1:
                new_k = parent_k
            else:
                new_k = parent_k.copy()
                for r in range(int(mask.sum())):
                    pk = int(parent_k[r])
                    if pk == 0:
                        new_k[r] = 1
                    elif pk == n_val - 1:
                        new_k[r] = pk - 1
                    else:
                        new_k[r] = pk + int(rng.choice([-1, 1]))
        else:
            if n_val <= 1:
                new_k = parent_k
            else:
                n_mut = int(mask.sum())
                new_k = parent_k.copy()
                for row in range(n_mut):
                    choices = np.delete(np.arange(n_val), parent_k[row])
                    new_k[row] = rng.choice(choices)
        x[mask, idx] = values[new_k]


# ===================================================================
# Multiprocessing render + measurement workers
# ===================================================================

def load_presets_json(path: Path) -> dict[int, dict]:
    """Load an HCP presets ``.json`` (``{id: preset}``) with integer ids."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {int(k): v for k, v in data.items()}


def make_preset_renderer(
    synth_path: str,
    sample_rate: int,
    render_duration: float,
    excl_param_idx: list[int],
    excl_param_val: list[float],
    midi_note: int,
    midi_velocity: int,
    midi_duration: float,
) -> PresetRenderer:
    """Mono, un-normalized renderer with excluded params pinned (one per worker)."""
    renderer = PresetRenderer(
        synth_path=synth_path,
        sample_rate=sample_rate,
        render_duration_in_sec=render_duration,
        convert_to_mono=True,
        normalize_audio=False,
        fadeout_in_sec=0.1,
    )
    renderer.set_parameters(excl_param_idx, excl_param_val)
    renderer.set_midi_parameters(midi_note, midi_velocity, midi_duration)
    return renderer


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

    from quality import integrated_loudness_lufs, peak_to_dbfs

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
        from quality import QualityConfig

        self.quality_cfg = quality_cfg if quality_cfg is not None else QualityConfig()

        # Batched GPU pitch; only loaded when quality is in use so ns/dds runs
        # never import torchcrepe. Multi-GPU: a persistent pool of spawned
        # workers (one per spare device) that runs overlapped with the CLAP
        # forward; otherwise an in-process estimator on the main device.
        self.pitch_estimator = None
        self.pitch_pool = None
        if compute_quality:
            from crepe_pitch import (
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

        from quality import audible_by_lufs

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
