"""Tests for the pitch×loudness quality objective (quality.py) and the
batched torchcrepe median-F0 estimator (crepe_pitch.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quality import (  # noqa: E402
    QualityConfig,
    audible_by_peak_dbfs,
    combined_quality,
    loudness_objective,
    peak_to_dbfs,
    pitch_objective,
    sigmoid_plateau_objective,
)

CFG = QualityConfig()


# ===================================================================
# Pitch objective: exp(-b*z^2 + k*cos(2*pi*z)) / exp(k)
# ===================================================================

def test_pitch_peak_at_reference():
    score = pitch_objective(np.array([CFG.pitch_ref_hz]), CFG)
    assert np.isclose(score[0], CFG.objective_scale, rtol=1e-9)


@pytest.mark.parametrize("octaves", [-2, -1, 1, 2])
def test_pitch_local_peaks_at_octaves(octaves):
    f0 = CFG.pitch_ref_hz * 2.0 ** octaves
    score = pitch_objective(np.array([f0]), CFG)
    expected = np.exp(CFG.pitch_k - CFG.pitch_b * octaves ** 2) / np.exp(CFG.pitch_k)
    expected *= CFG.objective_scale
    assert np.isclose(score[0], expected, rtol=1e-9)
    assert score[0] < CFG.objective_scale


def test_pitch_decays_between_octaves():
    ref = CFG.pitch_ref_hz
    at_octave = pitch_objective(np.array([ref, 2 * ref]), CFG)
    tritone = pitch_objective(np.array([ref * 2.0 ** 0.5]), CFG)  # z = 0.5
    assert tritone[0] < at_octave.min() * 1e-3  # comb valley is deep for k~6


def test_pitch_invalid_scores_zero():
    score = pitch_objective(np.array([np.nan, 0.0, -5.0, np.inf]), CFG)
    assert np.all(score[:3] == 0.0)
    assert score[3] == 0.0  # inf is not finite either


# ===================================================================
# Loudness objective (sigmoid plateau)
# ===================================================================

def test_sigmoid_plateau_center():
    score = sigmoid_plateau_objective(np.array([3200.0]), 2200.0, 4200.0, 0.002, scale=10.0)
    assert score[0] > 9.9


def test_sigmoid_plateau_falls_off_outside():
    score = sigmoid_plateau_objective(np.array([500.0, 9000.0]), 2200.0, 4200.0, 0.002)
    assert np.all(score < 1e-2)


def test_sigmoid_plateau_edges_are_half():
    score = sigmoid_plateau_objective(np.array([2200.0, 4200.0]), 2200.0, 4200.0, 0.002, scale=10.0)
    assert np.allclose(score, 5.0, atol=1e-3)


def test_sigmoid_plateau_nan_scores_zero():
    score = sigmoid_plateau_objective(np.array([np.nan]), 0.0, 1.0, 1.0)
    assert score[0] == 0.0


def test_loudness_plateau_center():
    score = loudness_objective(np.array([-30.0]), CFG)
    assert score[0] > 9.9


def test_loudness_falls_off_outside_plateau():
    score = loudness_objective(np.array([-70.0, 0.0]), CFG)
    assert np.all(score < 1e-2)


def test_loudness_silence_and_nan_score_zero():
    score = loudness_objective(np.array([-np.inf, np.nan]), CFG)
    assert score[0] == 0.0
    assert score[1] == 0.0
    assert np.all(np.isfinite(score))


def test_loudness_edges_are_half():
    score = loudness_objective(np.array([CFG.lufs_lo, CFG.lufs_hi]), CFG)
    assert np.allclose(score, CFG.objective_scale * 0.5, atol=1e-3)


# ===================================================================
# Combined quality
# ===================================================================

def test_combined_quality_product_and_shape():
    pitch_hz = np.array([CFG.pitch_ref_hz, np.nan, 440.0])
    lufs = np.array([-30.0, -30.0, -np.inf])
    q, sub = combined_quality(pitch_hz, lufs, CFG)
    assert q.shape == (3,)
    assert np.all(np.isfinite(q))
    assert np.allclose(q, sub["pitch"] * sub["loudness"])
    assert q[0] > 0.0
    assert q[1] == 0.0  # unvoiced pitch kills the product
    assert q[2] == 0.0  # silence kills the product


# ===================================================================
# Audibility helpers (unchanged semantics, quick regression)
# ===================================================================

def test_audibility_flag():
    peaks = np.array([peak_to_dbfs(1.0), peak_to_dbfs(0.01), -np.inf])
    audible = audible_by_peak_dbfs(peaks, threshold_db=-22.5)
    assert audible.tolist() == [True, False, False]


# ===================================================================
# CrepePitchEstimator on a synthetic sine (CPU)
# ===================================================================

def _sine(freq_hz: float, duration_sec: float, sr: int) -> np.ndarray:
    t = np.arange(int(sr * duration_sec)) / sr
    return (0.5 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def test_crepe_median_f0_on_sine():
    pytest.importorskip("torchcrepe")
    torch = pytest.importorskip("torch")
    from crepe_pitch import CrepePitchEstimator

    render_sr = 32_000
    sine = _sine(220.0, 2.0, render_sr)
    silence = np.zeros_like(sine)
    batch = torch.from_numpy(np.stack([sine, silence]))

    est = CrepePitchEstimator(
        render_sample_rate=render_sr,
        device="cpu",
        model=CFG.crepe_model,
        hop_ms=CFG.crepe_hop_ms,
        fmin=CFG.crepe_fmin,
        fmax=CFG.crepe_fmax,
        decoder=CFG.crepe_decoder,
        batch_rows=256,
        periodicity_threshold=CFG.crepe_periodicity_threshold,
    )
    f0 = est(batch)

    assert f0.shape == (2,)
    assert abs(f0[0] - 220.0) < 5.0, f"median f0 {f0[0]:.2f} Hz, expected ~220"
    assert np.isnan(f0[1]), "silence should have no voiced frames"


# ===================================================================
# CrepePitchPool: multi-process sharding must match the single path
# ===================================================================

def test_crepe_pool_matches_single_estimator():
    pytest.importorskip("torchcrepe")
    torch = pytest.importorskip("torch")
    from crepe_pitch import CrepePitchEstimator, CrepePitchPool

    render_sr = 32_000
    batch_np = np.stack([
        _sine(220.0, 2.0, render_sr),
        np.zeros(int(render_sr * 2.0), dtype=np.float32),
        _sine(330.0, 2.0, render_sr),
        _sine(440.0, 2.0, render_sr),
    ])

    kwargs = dict(
        render_sample_rate=render_sr,
        model="tiny",
        hop_ms=CFG.crepe_hop_ms,
        fmin=CFG.crepe_fmin,
        fmax=CFG.crepe_fmax,
        decoder=CFG.crepe_decoder,
        batch_rows=256,
        periodicity_threshold=CFG.crepe_periodicity_threshold,
    )

    single = CrepePitchEstimator(device="cpu", **kwargs)
    ref = single(torch.from_numpy(batch_np))

    pool = CrepePitchPool(["cpu", "cpu"], **kwargs)
    try:
        pool.submit(batch_np)
        got = pool.collect()
        pool.submit(batch_np)
        got2 = pool.collect()
    finally:
        pool.close()

    assert got.shape == ref.shape == (4,)
    assert np.isnan(got[1]) and np.isnan(got2[1]) and np.isnan(ref[1])
    voiced = [0, 2, 3]
    assert np.allclose(got[voiced], ref[voiced], rtol=0.02), f"pool {got} != single {ref}"
    assert np.allclose(got2[voiced], ref[voiced], rtol=0.02)


def test_resolve_crepe_devices():
    from crepe_pitch import resolve_crepe_devices

    assert resolve_crepe_devices(None, "cuda:0") == []
    assert resolve_crepe_devices("main", "cuda:0") == []
    assert resolve_crepe_devices("cpu,cpu", "cpu") == ["cpu", "cpu"]
    import torch

    if not torch.cuda.is_available():
        assert resolve_crepe_devices("auto", "cpu") == []
