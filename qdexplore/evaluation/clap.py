"""CLAP audio feature extractor for ``qd_explore.py`` (``qdexplore.evaluation.render.RenderEngine``).

Wraps ``laion_clap.CLAP_Module`` behind a plain tensor-in / tensor-out interface:

    ``__call__(Tensor[N, T] @ render_sample_rate) -> Tensor[N, 512]``

Audio is resampled internally from ``render_sample_rate`` to
``clap_sample_rate`` (48 kHz) and handed to LAION CLAP at its native length.
We do **not** pad/truncate to CLAP's 10 s window ourselves with silence — see
below for why, and how length normalization is actually done.

Fast path (bypasses ``CLAP_Module.get_audio_embedding_from_data``)
--------------------------------------------------------------------
Profiling showed CLAP embedding dominating iteration time (far more than
rendering), and that cost barely moved when ``forward_chunk_size`` was
increased — a strong signal that the bottleneck wasn't GPU compute
parallelism but per-item overhead. Tracing ``laion_clap``'s actual call path
(``hook.py`` -> ``training/data.py`` -> ``model.py`` -> ``htsat.py``) confirms
why: ``get_audio_embedding_from_data`` runs a *pure-Python for-loop over every
row* (16-bit quantize round-trip + repeat-pad/crop), after moving the whole
batch off the GPU to numpy; then ``model.get_audio_embedding`` runs a *second*
per-row Python loop to re-batch those rows before finally uploading back to
GPU for the actual HTSAT forward. That is two full Python loops plus a
GPU->CPU->GPU round trip per call, on top of the real transformer compute.

We bypass all of that. When ``enable_fusion=False`` (the only mode this
project uses — see ``__init__``), ``HTSAT_Swin_Transformer.forward`` only
ever reads ``x["waveform"]`` (confirmed in ``htsat.py``); ``"longer"`` and
``"mel_fusion"`` are irrelevant. Since every row in a batch shares the same
input length (renders are always ``render_duration`` seconds), the
quantization and repeat-pad/crop steps that ``laion_clap`` does per-row can
instead be done as a *single vectorized tensor op* across the whole chunk,
entirely on-device, and the embedding computed by calling
``model.encode_audio`` + ``model.audio_projection`` + normalize directly —
exactly what ``model.get_audio_embedding`` does internally, minus its
per-row Python loop.

The CLAP forward is still dispatched in chunks of ``forward_chunk_size`` rows,
but now purely to bound peak GPU activation memory (not to limit a Python
loop) — necessary because pyribs ``ask()`` produces hundreds of candidates per
iteration and HTSAT activations scale poorly with batch on long
mel-spectrograms.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.functional as AF


def _ensure_writable_hf_hub_cache_env() -> None:
    """LAION CLAP loads BERT via Hugging Face. With ``docker --user uid:gid``,
    HOME is often ``/``, so transformers targets ``/.cache`` and raises
    PermissionError. Fall back to ``/tmp`` when ``HF_HOME`` is not already set.
    """
    if os.environ.get("HF_HOME"):
        Path(os.environ["HF_HOME"]).mkdir(parents=True, exist_ok=True)
        tc = os.environ.get("TRANSFORMERS_CACHE")
        if tc:
            Path(tc).mkdir(parents=True, exist_ok=True)
        return
    root = Path("/tmp/novelty_hf_cache")
    root.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(root)
    tcache = root / "transformers"
    tcache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TRANSFORMERS_CACHE", str(tcache))


def _quantize_roundtrip(audio: torch.Tensor) -> torch.Tensor:
    """Vectorized equivalent of ``laion_clap``'s
    ``int16_to_float32(float32_to_int16(x))`` (``training/data.py``): clamps
    to [-1, 1], truncates through a 16-bit integer representation, and
    converts back. Replicates the 16-bit quantization ``laion_clap`` applies
    to its own inputs, as one op for the whole batch instead of its per-row
    Python loop.
    """
    x = torch.clamp(audio, min=-1.0, max=1.0)
    x = (x * 32767.0).to(torch.int16)
    return x.to(torch.float32) / 32767.0


class ClapAudioFe(nn.Module):
    """LAION CLAP audio feature extractor.

    Accepts mono waveforms at ``render_sample_rate``, resamples to
    ``clap_sample_rate`` (default 48 kHz), and returns CLAP audio embeddings
    of shape ``(N, 512)``. Length normalization to CLAP's internal
    ``clip_samples`` window (repeat-pad for short clips, crop for long ones)
    is done by ``forward`` itself, vectorized — see the module docstring.

    Attributes:
        out_features: Output embedding dimension (512 for LAION CLAP).
    """

    out_features: int = 512

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        clap_sample_rate: int = 48_000,
        enable_fusion: bool = False,
        render_sample_rate: int = 32_000,
        forward_chunk_size: int = 32,
    ) -> None:
        super().__init__()
        if enable_fusion:
            raise ValueError(
                "ClapAudioFe's forward() only implements the non-fusion "
                "HTSAT branch (see module docstring for why); "
                "enable_fusion=True is not supported."
            )
        _ensure_writable_hf_hub_cache_env()

        import laion_clap

        self._clap_sr = int(clap_sample_rate)
        self._render_sr = int(render_sample_rate)
        self._forward_chunk_size = max(1, int(forward_chunk_size))
        self._empty_cache = True  # MultiDeviceFe turns this off (it empties once per batch)
        self._warned_long_clip = False

        self._model = laion_clap.CLAP_Module(enable_fusion=False)
        self._model.load_ckpt(str(checkpoint))
        self._model.eval()
        self._clip_samples = int(self._model.model_cfg["audio_cfg"]["clip_samples"])

    def to(self, *args, **kwargs):
        # laion_clap.CLAP_Module wraps its own device management outside of the
        # standard nn.Module parameter tree, so move it explicitly.
        device = args[0] if args else kwargs.get("device")
        if device is not None:
            device_str = str(device)
            if "cuda" in device_str and torch.cuda.is_available():
                # .to(device), not .cuda(): .cuda() ignores the index and lands on
                # the current device, which would put every replica on cuda:0.
                self._model = self._model.to(torch.device(device_str))
            elif "mps" in device_str and torch.backends.mps.is_available():
                self._model = self._model.to("mps")
        return super().to(*args, **kwargs)

    @property
    def preferred_batch_size(self) -> int:
        return int(self._forward_chunk_size)

    def _fit_to_clip_samples(self, audio: torch.Tensor) -> torch.Tensor:
        """Vectorized equivalent of ``laion_clap``'s per-row repeat-pad /
        random-crop to ``clip_samples`` — one op for the whole batch, since
        every row shares the same input length (fixed ``render_duration``).
        """
        t = audio.shape[1]
        clip_samples = self._clip_samples
        if t == clip_samples:
            return audio
        if t < clip_samples:
            n_repeat = clip_samples // t
            audio = audio.repeat(1, n_repeat)
            remainder = clip_samples - audio.shape[1]
            if remainder > 0:
                audio = F.pad(audio, (0, remainder))
            return audio

        # t > clip_samples: not exercised by any current config (all
        # render_duration <= 10 s). Uses one shared random crop offset for
        # the whole batch rather than laion_clap's per-row independent
        # rand_trunc — fine for occasional long clips, but flagged loudly
        # since it's an intentional simplification of the original semantics.
        if not self._warned_long_clip:
            print(
                f"  [clap] WARNING: audio ({t} samples) longer than CLAP's "
                f"clip_samples window ({clip_samples}); using a single "
                "shared random crop for the whole batch instead of "
                "laion_clap's per-row independent rand_trunc. Only matters "
                "if render_duration exceeds CLAP's ~10s window.",
                flush=True,
            )
            self._warned_long_clip = True
        overflow = t - clip_samples
        idx = int(torch.randint(0, overflow + 1, (1,)).item())
        return audio[:, idx: idx + clip_samples]

    @torch.no_grad()
    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """Embed a batch of mono waveforms.

        Args:
            audio: ``(N, T)`` or ``(N, 1, T)`` float32 tensor at
                ``render_sample_rate``. May live on CPU or GPU; only one
                ``forward_chunk_size`` slice is uploaded / resampled at a
                time so peak VRAM stays bounded across large pyribs batches.

        Returns:
            ``(N, 512)`` float32 tensor of CLAP audio embeddings (CPU).
        """
        if audio.ndim == 3:
            audio = audio.squeeze(1)

        model = self._model.model
        device = next(model.parameters()).device
        n = audio.shape[0]
        chunk = self._forward_chunk_size
        out_chunks: list[torch.Tensor] = []
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            chunk_audio = audio[start:end]
            if chunk_audio.device != device:
                chunk_audio = chunk_audio.to(device, non_blocking=True)
            if self._render_sr != self._clap_sr:
                chunk_audio = AF.resample(chunk_audio, self._render_sr, self._clap_sr)
            chunk_audio = _quantize_roundtrip(chunk_audio)
            chunk_audio = self._fit_to_clip_samples(chunk_audio)
            embed = model.encode_audio(
                {"waveform": chunk_audio}, device=device
            )["embedding"]
            embed = model.audio_projection(embed)
            embed = F.normalize(embed, dim=-1)
            out_chunks.append(embed.cpu())
            del chunk_audio
            if self._empty_cache and torch.cuda.is_available():
                torch.cuda.empty_cache()

        return torch.cat(out_chunks, dim=0).float()
