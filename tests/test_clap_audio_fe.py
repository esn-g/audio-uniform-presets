"""Equivalence test for ``ClapAudioFe``'s vectorized fast forward path.

``clap_audio_fe.ClapAudioFe.forward`` bypasses ``laion_clap``'s public
``CLAP_Module.get_audio_embedding_from_data`` for speed (see the module
docstring in ``clap_audio_fe.py`` for why). This test confirms that bypass
still produces (near-)identical embeddings to the original public-API call,
using the *same* loaded model weights for both paths so any difference is
attributable purely to the vectorization, not the checkpoint. This matters
because the CLAP embedding feeds the cached PCA measure space directly
(``get_or_train_pca``) -- silent drift here would invalidate existing
``pca_model_*.joblib`` caches without anyone noticing.

Skipped unless ``laion_clap`` is importable *and* the checkpoint referenced
by ``configs/base.yaml`` (``audio_fe.clap_checkpoint``) is present on disk --
that checkpoint is a large binary not always available (e.g. a fresh
``qdtest``-style dev env before it's been copied over).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

pytest.importorskip("laion_clap")
torch = pytest.importorskip("torch")

with open(ROOT / "configs" / "base.yaml") as f:
    _BASE_CFG = yaml.safe_load(f)

_FE_CFG = _BASE_CFG["audio_fe"]
_CHECKPOINT = ROOT / _FE_CFG["clap_checkpoint"]
if not _CHECKPOINT.exists():
    pytest.skip(
        f"CLAP checkpoint not found at {_CHECKPOINT}; skipping fast-path "
        "equivalence test.",
        allow_module_level=True,
    )

from clap_audio_fe import ClapAudioFe  # noqa: E402

_RENDER_SR = int(_BASE_CFG.get("sample_rate", 32_000))


@pytest.fixture(scope="module")
def clap_fe() -> ClapAudioFe:
    fe = ClapAudioFe(
        checkpoint=str(_CHECKPOINT),
        clap_sample_rate=int(_FE_CFG.get("clap_sample_rate", 48_000)),
        enable_fusion=False,
        render_sample_rate=_RENDER_SR,
        forward_chunk_size=8,
    )
    fe.eval()
    return fe


def _old_path_embed(fe: ClapAudioFe, audio: "torch.Tensor") -> "torch.Tensor":
    """Reference embedding via laion_clap's own public API -- mirrors what
    ``ClapAudioFe.forward`` did before the fast-path rewrite.
    """
    if fe._render_sr != fe._clap_sr:
        import torchaudio.functional as AF

        audio = AF.resample(audio, fe._render_sr, fe._clap_sr)
    waveforms_np = audio.cpu().numpy().astype(np.float32)
    with torch.no_grad():
        emb = fe._model.get_audio_embedding_from_data(x=waveforms_np, use_tensor=False)
    return torch.from_numpy(np.asarray(emb, dtype=np.float32))


def _tone_batch(duration_sec: float, render_sr: int) -> "torch.Tensor":
    """A few distinct tones + a little noise, long enough to exercise
    repeat-padding (durations below CLAP's ~10s clip_samples window)."""
    n_samples = int(duration_sec * render_sr)
    t = np.arange(n_samples) / render_sr
    rng = np.random.default_rng(0)
    rows = [
        0.2 * np.sin(2 * np.pi * freq * t) + 0.01 * rng.standard_normal(n_samples)
        for freq in (220.0, 440.0, 880.0)
    ]
    return torch.from_numpy(np.stack(rows, axis=0).astype(np.float32))


@pytest.mark.parametrize("duration_sec", [2.0, 5.0])
def test_fast_path_matches_public_api(clap_fe: ClapAudioFe, duration_sec: float) -> None:
    audio = _tone_batch(duration_sec, _RENDER_SR)

    fast = clap_fe(audio).detach().cpu().numpy()
    ref = _old_path_embed(clap_fe, audio).detach().cpu().numpy()

    assert fast.shape == ref.shape == (audio.shape[0], clap_fe.out_features)

    # Cosine similarity per row: robust to any tiny numeric noise from
    # skipping the intermediate CPU<->numpy hops and per-row Python loops.
    cos = np.sum(fast * ref, axis=1) / (
        np.linalg.norm(fast, axis=1) * np.linalg.norm(ref, axis=1) + 1e-12
    )
    assert np.all(cos > 0.999), f"cosine similarities too low: {cos}"


def test_fusion_rejected() -> None:
    with pytest.raises(ValueError):
        ClapAudioFe(checkpoint=str(_CHECKPOINT), enable_fusion=True)
