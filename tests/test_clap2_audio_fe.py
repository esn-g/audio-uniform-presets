"""Tests for the CLAP2 feature extractor (qdexplore/evaluation/clap2.py).

Uses the smallest model (override with QDEXPLORE_CLAP2_TEST_MODEL). Skipped when
open_clip is not installed or the weights cannot be loaded (e.g. offline).
"""

from __future__ import annotations

import os

import pytest

torch = pytest.importorskip("torch")
open_clip = pytest.importorskip("open_clip")

from qdexplore.evaluation.clap2 import Clap2AudioFe  # noqa: E402

MODEL = os.environ.get("QDEXPLORE_CLAP2_TEST_MODEL", "hf-hub:laion/clap2-xxs-audioxl-s1B")
SR = 32_000


@pytest.fixture(scope="module")
def fe():
    try:
        return Clap2AudioFe(MODEL, render_sample_rate=SR, forward_chunk_size=2).eval()
    except Exception as e:  # network / hub errors
        pytest.skip(f"cannot load {MODEL}: {type(e).__name__}: {e}")


def _clips(n: int, seconds: float = 5.0) -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    t = int(seconds * SR)
    env = torch.linspace(1.0, 0.0, t)
    return torch.randn(n, t, generator=g) * 0.2 * env


def test_shape_and_unit_norm(fe):
    emb = fe(_clips(5))
    assert emb.shape == (5, fe.out_features)
    assert emb.device.type == "cpu" and emb.dtype == torch.float32
    torch.testing.assert_close(emb.norm(dim=-1), torch.ones(5), atol=1e-5, rtol=0)


def test_chunking_does_not_change_embeddings(fe):
    audio = _clips(5)
    chunked = fe(audio)  # forward_chunk_size=2 -> chunks of 2, 2, 1
    single = torch.cat([fe(audio[i:i + 1]) for i in range(5)])
    torch.testing.assert_close(chunked, single, atol=1e-5, rtol=0)


def test_matches_reference_open_clip_pipeline(fe):
    """Same result as OpenCLIP's documented usage (transform + encode_audio)."""
    model, factory = open_clip.create_model_from_pretrained(MODEL)
    model.eval()
    x = factory(model.audio.cfg.audio_seq_len)((_clips(1), SR))
    with torch.no_grad():
        ref = model.encode_audio({k: v[None] for k, v in x.items()}, normalize=True)
    torch.testing.assert_close(fe(_clips(1)), ref.float(), atol=1e-5, rtol=0)


def test_other_render_sample_rate_is_resampled(fe):
    fe16 = Clap2AudioFe(MODEL, render_sample_rate=16_000)
    emb = fe16(torch.randn(2, 16_000 * 2) * 0.1)
    assert emb.shape == (2, fe.out_features)
