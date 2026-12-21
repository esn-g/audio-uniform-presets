"""Quality objective for the QD encoding-space explorer (``qd_explore.py``).

Two sub-objectives multiplied into one scalar (each in ``[0, objective_scale]``,
default scale 10):

    quality = pitch × loudness

Pitch — Gaussian-comb in log-frequency space, **rescaled to ``objective_scale``**
at the reference octave::

    z = log2(f0 / pitch_ref_hz)
    pitch_objective = exp(-b * z^2 + k * cos(2*pi*z)) / exp(k) * objective_scale

The per-render f0 is the **median framewise F0 from torchcrepe** (voiced
frames only), computed as one batched GPU call in ``qdexplore.evaluation.render.RenderEngine``
— see ``pitch.py``. ``nan`` (no voiced frames) scores 0.

Loudness — symmetric sigmoid plateau over integrated loudness (LUFS,
ITU-R BS.1770 via ``pyloudnorm``, computed inside the render workers)::

    loudness_objective = (expit(c*(x - lo)) - expit(c*(x - hi))) * objective_scale

~``objective_scale`` between ``lo`` and ``hi`` (defaults -50 / -10 LUFS),
smoothly falling to 0 outside. ``expit`` handles the ``-inf`` LUFS that
pyloudnorm returns for silence without overflow (score cleanly 0).

Pure novelty search (``mode: ns``) does not use quality at all; the engine
simply skips measurements when ``compute_quality`` is disabled.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

# Sentinel for "measurement failed / not computed". Stored in the raw measurement
# arrays; mapped to a score of 0.0 by the objectives.
NAN = float("nan")


# ===================================================================
# Cheap per-render level helpers (audibility flag; called in workers)
# ===================================================================

def rms_to_dbfs(rms: float) -> float:
    """Convert a linear RMS amplitude to dBFS (``20*log10(rms)``)."""
    if not np.isfinite(rms) or rms <= 0.0:
        return -np.inf
    return float(20.0 * np.log10(rms))


def peak_to_dbfs(peak: float) -> float:
    """Convert a linear peak amplitude to dBFS (``20*log10(peak)``)."""
    if not np.isfinite(peak) or peak <= 0.0:
        return -np.inf
    return float(20.0 * np.log10(peak))


def audible_by_peak_dbfs(
    peak_dbfs: np.ndarray,
    threshold_db: float = -22.5,
) -> np.ndarray:
    """Return a boolean mask: ``True`` when peak dBFS is at or above ``threshold_db``."""
    peak_dbfs = np.asarray(peak_dbfs, dtype=np.float64)
    return np.isfinite(peak_dbfs) & (peak_dbfs >= float(threshold_db))


def audible_by_lufs(
    lufs: np.ndarray,
    threshold_lufs: float = -55.0,
) -> np.ndarray:
    """Return a boolean mask: ``True`` when integrated loudness (LUFS) is at or
    above ``threshold_lufs``.  ``-inf`` (silence) and ``nan`` (measurement
    failed) both score ``False`` cleanly without special-casing."""
    lufs = np.asarray(lufs, dtype=np.float64)
    return np.isfinite(lufs) & (lufs >= float(threshold_lufs))


def integrated_loudness_lufs(audio: np.ndarray, meter) -> float:
    """Integrated loudness (LUFS) of one mono render via a ``pyloudnorm.Meter``.

    Returns ``-inf`` for silence (pyloudnorm's own convention) and ``nan`` on
    failure (e.g. clip shorter than the gating block).
    """
    x = np.asarray(audio, dtype=np.float64)
    if x.ndim == 2:
        x = np.mean(x, axis=0)
    x = np.squeeze(x).ravel()
    if x.size == 0:
        return NAN
    try:
        return float(meter.integrated_loudness(x))
    except Exception:
        return NAN


# ===================================================================
# Scoring config + objectives (called in the main process)
# ===================================================================

@dataclass(frozen=True)
class QualityConfig:
    """Objective parameters + torchcrepe settings, loaded from YAML ``quality:``."""

    # Pitch objective: exp(-b*z^2 + k*cos(2*pi*z)) / exp(k), z = log2(f0/ref)
    pitch_ref_hz: float = 261.63
    pitch_b: float = 0.3
    pitch_k: float = 5.992

    # Loudness objective: expit(c*(x - lo)) - expit(c*(x - hi))
    lufs_lo: float = -50.0
    lufs_hi: float = -10.0
    lufs_c: float = 0.7
    audibility_scale: float = 1.0  # extra multiplier on loudness in combined quality
    objective_scale: float = 10.0  # max score for each sub-objective

    # torchcrepe (median framewise F0; see pitch.py)
    crepe_model: str = "full"
    crepe_hop_ms: float = 8.0
    crepe_fmin: float = 50.0
    crepe_fmax: float = 2006.0   # clamped to torchcrepe.MAX_FMAX at runtime
    crepe_decoder: str = "argmax"  # viterbi decodes per-row on CPU -- too slow here
    # CREPE "full" peaks at ~2.5 MB of live activations per CNN row, so the
    # per-forward-pass VRAM cost is ~2.5x this value in MB. 4096 ~ 10 GB,
    # which leaves headroom for fragmentation on a 24 GB card.
    crepe_batch_rows: int = 4096
    crepe_periodicity_threshold: float = 0.21
    # Devices for the pitch computation: "auto" = every visible CUDA device
    # except the main (CLAP) one, run as a persistent multi-process pool
    # overlapped with the CLAP forward; "all" = every visible CUDA device, the
    # main one included; "1,2" / "cuda:1,cuda:2" = explicit
    # pool; null / "main" = in-process on the main device (single-GPU path).
    crepe_devices: str | None = "auto"

    # Audibility threshold — clips with integrated loudness below this are
    # flagged as inaudible in the archive.  -55 LUFS is a reasonable silence
    # floor: music typically lives in the -23 to -10 LUFS range.
    audible_lufs_threshold: float = -55.0

    @classmethod
    def from_dict(cls, d: dict | None) -> "QualityConfig":
        d = dict(d or {})
        fields = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in d.items() if k in fields})


def sigmoid_plateau_objective(
    x: np.ndarray,
    lo: float,
    hi: float,
    c: float,
    *,
    scale: float = 1.0,
) -> np.ndarray:
    """Symmetric sigmoid plateau in ``[0, scale]``. ``nan`` scores 0."""
    x = np.asarray(x, dtype=np.float64)
    nan_mask = ~np.isfinite(x)
    score = expit(float(c) * (x - float(lo))) - expit(float(c) * (x - float(hi)))
    score[nan_mask] = 0.0
    return np.clip(score * float(scale), 0.0, float(scale))


def pitch_objective(f0_hz: np.ndarray, cfg: QualityConfig) -> np.ndarray:
    """Gaussian-comb pitch objective; reference octave peaks at ``objective_scale``."""
    f0 = np.asarray(f0_hz, dtype=np.float64)
    valid = np.isfinite(f0) & (f0 > 0.0)
    z = np.zeros_like(f0)
    z[valid] = np.log2(f0[valid] / float(cfg.pitch_ref_hz))
    raw = np.exp(
        -float(cfg.pitch_b) * z ** 2
        + float(cfg.pitch_k) * np.cos(2.0 * np.pi * z)
    )
    norm = np.exp(float(cfg.pitch_k))
    score = np.where(valid, raw / norm, 0.0)
    return score * float(cfg.objective_scale)


def loudness_objective(lufs: np.ndarray, cfg: QualityConfig) -> np.ndarray:
    """Symmetric sigmoid plateau over integrated loudness. ``nan`` scores 0;
    ``-inf`` (silence) naturally scores 0 through ``expit``."""
    x = np.asarray(lufs, dtype=np.float64)
    nan_mask = np.isnan(x)
    x = np.where(nan_mask, -np.inf, x)
    return sigmoid_plateau_objective(
        x,
        float(cfg.lufs_lo),
        float(cfg.lufs_hi),
        float(cfg.lufs_c),
        scale=float(cfg.objective_scale),
    ) * float(cfg.audibility_scale)


def combined_quality(
    pitch_hz: np.ndarray,
    lufs: np.ndarray,
    cfg: QualityConfig,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Return ``(quality, subscores)`` where quality is pitch × loudness.
    Each sub-objective is in ``[0, objective_scale]``."""
    sub = {
        "pitch": pitch_objective(pitch_hz, cfg),
        "loudness": loudness_objective(lufs, cfg),
    }
    return sub["pitch"] * sub["loudness"], sub
