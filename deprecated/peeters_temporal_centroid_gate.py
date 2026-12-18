"""
Peeters et al. (2011) JASA global temporal centroid (``g_temporal_centroid_s``).

Same pipeline as ``timbre/extract_peeters2011_features.extract_one_wav`` temporal
globals: TEE ``TemporalMetrics.temporal_centroid`` with log-attack patch.

Lives next to ``lehman.py`` so Docker images built from ``novelty_search/`` only
still resolve imports; mirrors ``timbre/peeters_temporal_centroid_gate.py`` logic.
Requires PyTimbre (see ``timbre/README_PEETERS2011.md``).
"""

from __future__ import annotations

import numpy as np

from pytimbre_temporal_patch import apply_temporal_log_attack_patch, scalar_float


def temporal_centroid_s_peeters2011(samples: np.ndarray, sample_rate: float) -> float:
    """Return centroid time in seconds; ``nan`` if computation fails."""

    from pytimbre.audio import Waveform
    from pytimbre.timbre_features.metrics.temporal import TemporalMetrics

    apply_temporal_log_attack_patch()

    x = np.asarray(samples, dtype=np.float64)
    if x.ndim == 2:
        x = np.mean(x, axis=0)
    x = np.squeeze(x).ravel()
    if x.size == 0:
        return float("nan")

    wfm = Waveform(
        pressures=x.copy(),
        sample_rate=float(sample_rate),
        start_time=0.0,
        remove_dc_offset=True,
        is_continuous_wfm=True,
        is_steady_state=True,
    )

    tm = TemporalMetrics()
    tm.waveform = wfm
    try:
        return scalar_float(tm.temporal_centroid)
    except Exception:
        return float("nan")
