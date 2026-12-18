"""
Mean harmonic fundamental f0 gate (Peeters et al. 2011 JASA toolbox track ``harm_f0``).

Two backends — controlled by ``USE_LIBROSA_YIN``:

``USE_LIBROSA_YIN = True``  (default, recommended)
    Uses ``librosa.yin`` — a fully vectorised YIN estimator.  One call processes
    the whole signal in numpy; no Python frame loop.  ~100× faster than the
    pytimbre path for a 5 s / 32 kHz clip.  Requires ``librosa`` (see
    requirements.txt).

``USE_LIBROSA_YIN = False``
    Original pytimbre ``HarmonicMetrics`` path, capped at ``_MAX_FRAMES`` frames.
    Mirrors ``timbre/extract_peeters2011_features.py`` exactly but is slow.
    Keep as fallback when pytimbre accuracy is needed for analysis (not search).

In both cases ``nan`` is returned when no voiced/finite frames are found.
Requires PyTimbre for the fallback path (see ``timbre/README_PEETERS2011.md``).
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Toggle: set to False to fall back to the original pytimbre frame-loop path.
# ---------------------------------------------------------------------------
USE_LIBROSA_YIN = True

# librosa.pyin pitch range. DX7 pitched material is roughly 50–2000 Hz.
# pyin returns nan for unvoiced / silent frames, which _mean_over_finite
# then excludes — unlike yin, which always returns a value (even for silence).
_YIN_FMIN_HZ = 50.0
_YIN_FMAX_HZ = 2000.0

# ---------------------------------------------------------------------------
# Pytimbre fallback: Peeters STFT framing (Sec. II.B).
# frame_len and hop_len are derived dynamically from the actual sample rate so
# that the physical duration matches the 44100 Hz reference (fixes wrong FFT
# size when running at 32000 Hz — previously hardcoded as 743 samples).
# ---------------------------------------------------------------------------
_FRAME_SAMPLES_REF = 1025
_HOP_SAMPLES_REF = 256
_REF_FS = 44100.0
_FRAME_SEC = _FRAME_SAMPLES_REF / _REF_FS
_HOP_SEC = _HOP_SAMPLES_REF / _REF_FS

# Maximum number of frames for the pytimbre fallback path. Analysing all
# ~860 frames of a 5 s / 32 kHz clip in a Python loop dominates wall time.
# 80 frames ≈ first ~1.9 s of note body.
_MAX_FRAMES = 80


# ---------------------------------------------------------------------------
# Internal helpers (pytimbre path only)
# ---------------------------------------------------------------------------

def _nextpow2(n: int) -> int:
    return int(2 ** int(np.ceil(np.log2(max(2, n)))))


def _pad_waveform(wfm, target_len: int):
    from pytimbre.audio import Waveform

    x = np.asarray(wfm.samples, dtype=np.float64).ravel()
    if x.size >= target_len:
        x = x[:target_len]
    else:
        z = np.zeros(target_len, dtype=np.float64)
        z[: x.size] = x
        x = z
    return Waveform(
        pressures=x,
        sample_rate=float(wfm.sample_rate),
        start_time=0.0,
        remove_dc_offset=False,
        is_continuous_wfm=wfm.is_continuous,
        is_steady_state=wfm.is_steady_state,
        header=wfm.header,
    )


def _mean_over_finite(values) -> float:
    x = np.asarray(values, dtype=np.float64).ravel()
    x = x[np.isfinite(x) & (x > 0)]
    if x.size == 0:
        return float("nan")
    return float(np.mean(x))


# ---------------------------------------------------------------------------
# Fast path: librosa YIN
# ---------------------------------------------------------------------------

def _f0_mean_librosa_yin(x: np.ndarray, sample_rate: float) -> float:
    """Vectorised pYIN via librosa — ~100× faster than the pytimbre frame loop.

    Uses ``pyin`` (probabilistic YIN) rather than plain ``yin``: pyin returns
    ``nan`` for unvoiced / silent frames, so the 3 s release tail after
    note-off does not pollute the mean.  Plain ``yin`` always returns a value
    (bounded to [fmin, fmax]) even for silence, which would push the mean
    above the 500 Hz threshold and reject everything.
    """
    import librosa

    f0, _voiced_flag, _voiced_probs = librosa.pyin(
        x,
        fmin=_YIN_FMIN_HZ,
        fmax=_YIN_FMAX_HZ,
        sr=int(sample_rate),
    )
    return _mean_over_finite(f0)


# ---------------------------------------------------------------------------
# Slow path: pytimbre HarmonicMetrics (original, frame-by-frame)
# ---------------------------------------------------------------------------

def _f0_mean_pytimbre(x: np.ndarray, sample_rate: float, max_frames: int) -> float:
    """Original pytimbre frame-loop path. Accurate but slow."""
    from pytimbre.audio import Waveform
    from pytimbre.spectral.spectral_frame_builder import FrameBuilder
    from pytimbre.spectral.spectra import Spectrum
    from pytimbre.timbre_features.metrics.harmonic import HarmonicMetrics

    fs = float(sample_rate)
    frame_len = max(2, round(_FRAME_SEC * fs))
    hop_len = max(1, round(_HOP_SEC * fs))
    overlap_pct = 1.0 - (hop_len / frame_len)
    fft_size = _nextpow2(frame_len)

    wfm = Waveform(
        pressures=x.copy(),
        sample_rate=fs,
        start_time=0.0,
        remove_dc_offset=True,
        is_continuous_wfm=True,
        is_steady_state=True,
    )

    data_len = int(len(wfm.samples))
    fb = FrameBuilder(fs=fs, overlap_pct=overlap_pct, frame_width_sec=_FRAME_SEC, data_length=data_len)
    n_frames = min(fb.complete_frame_count, max(1, max_frames))
    if n_frames <= 0:
        return float("nan")

    fb2 = FrameBuilder(fs=fs, overlap_pct=overlap_pct, frame_width_sec=_FRAME_SEC, data_length=data_len)

    f0_frames: list[float] = []
    for _ in range(n_frames):
        sub = fb2.get_next_waveform_subset(wfm)
        sub_p = _pad_waveform(sub, fft_size)
        try:
            spec = Spectrum.from_fourier_transform(sub_p, fft_size=fft_size)
            f = np.asarray(spec.frequencies, dtype=np.float64)
            p_lin = np.asarray(spec.pressures_pascals, dtype=np.float64).ravel()

            sp = Spectrum()
            sp._waveform = wfm
            sp._frequencies = f
            sp._acoustic_pressures_pascals = p_lin
            sp._time0 = spec.time
            sp._fft_size = fft_size

            hm = HarmonicMetrics(sp)
            feats = hm.get_features()
            f0_frames.append(float(np.asarray(feats["fundamental_frequency"]).ravel()[0]))
        except Exception:
            f0_frames.append(float("nan"))

    return _mean_over_finite(f0_frames)


# ---------------------------------------------------------------------------
# Public entry point (called from lehman._render_one)
# ---------------------------------------------------------------------------

def harmonic_f0_mean_hz_peeters2011(
    samples: np.ndarray,
    sample_rate: float,
    max_frames: int = _MAX_FRAMES,
) -> float:
    """Return mean harmonic f0 (Hz); ``nan`` if no voiced / finite frames.

    Uses ``librosa.yin`` when ``USE_LIBROSA_YIN`` is ``True`` (default),
    otherwise falls back to the pytimbre ``HarmonicMetrics`` frame loop capped
    at ``max_frames``.
    """
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim == 2:
        x = np.mean(x, axis=0)
    x = np.squeeze(x).ravel()
    if x.size == 0:
        return float("nan")

    try:
        if USE_LIBROSA_YIN:
            return _f0_mean_librosa_yin(x, sample_rate)
        return _f0_mean_pytimbre(x, sample_rate, max_frames)
    except Exception:
        return float("nan")
