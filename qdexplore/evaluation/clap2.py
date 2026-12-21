"""LAION CLAP2 audio feature extractor (``audio_fe.type: clap2``).

CLAP2 (Wijngaard et al., 2026, "LAION-Audio-XL", arXiv:2611.11592) is LAION's
successor to LAION-CLAP: a NaFlex ViT over 16x16 log-mel patches (128 mels,
50 Hz-16 kHz) at 32 kHz, trained on ~1.5B audio-text pairs. Weights are on the
Hugging Face hub and load through OpenCLIP (``open_clip_torch>=4.2.1``):

    hf-hub:laion/clap2-{xxs,xs,small,medium,large}-audioxl-s1B

Same interface as :class:`qdexplore.evaluation.clap.ClapAudioFe`:
``__call__(Tensor[N, T] @ render_sample_rate) -> Tensor[N, out_features]`` on
CPU, L2-normalized. ``out_features`` depends on the model size (224 for xxs)
and is read off a probe forward at construction.

Preprocessing is OpenCLIP's own patchify transform, applied per clip (CPU,
~3 ms per 5 s clip), so inputs match what the model saw in training exactly;
clips are then stacked into one batched forward. All rows of a batch must
have the same length, which holds for the engine (fixed ``render_duration``).
Clips are used at native length: no repeat-padding to a fixed window.
"""

from __future__ import annotations

import torch
from torch import nn

DEFAULT_CLAP2_MODEL = "hf-hub:laion/clap2-medium-audioxl-s1B"


class Clap2AudioFe(nn.Module):
    """LAION CLAP2 audio embeddings via OpenCLIP.

    Args:
        model: OpenCLIP model id, e.g. ``hf-hub:laion/clap2-medium-audioxl-s1B``.
        render_sample_rate: sample rate of the waveforms passed to ``forward``
            (resampled to the model's 32 kHz by OpenCLIP if different).
        forward_chunk_size: clips per model forward (bounds GPU memory).
    """

    def __init__(
        self,
        model: str = DEFAULT_CLAP2_MODEL,
        *,
        render_sample_rate: int = 32_000,
        forward_chunk_size: int = 128,
    ) -> None:
        super().__init__()
        import open_clip

        self.model_name = str(model)
        self.model, transform_factory = open_clip.create_model_from_pretrained(self.model_name)
        self.model.eval()
        # No token cap: clips keep their native length (5 s -> 256 patches).
        self._patchify = transform_factory(None)
        self._render_sr = int(render_sample_rate)
        self._forward_chunk_size = max(1, int(forward_chunk_size))
        self._empty_cache = True  # MultiDeviceFe turns this off (it empties once per batch)
        self.model_sample_rate = int(self.model.audio.cfg.sample_rate)
        self.out_features = int(self(torch.zeros(1, self._render_sr)).shape[1])

    @property
    def preferred_batch_size(self) -> int:
        return int(self._forward_chunk_size)

    def _patchify_batch(self, audio: torch.Tensor) -> dict[str, torch.Tensor]:
        items = [self._patchify((row.unsqueeze(0), self._render_sr)) for row in audio]
        return {k: torch.stack([it[k] for it in items]) for k in items[0]}

    @torch.no_grad()
    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """``(N, T)`` mono waveforms -> ``(N, out_features)`` L2-normalized, on CPU."""
        if audio.ndim != 2:
            raise ValueError(f"expected (N, T) mono audio, got shape {tuple(audio.shape)}")
        device = next(self.model.parameters()).device
        audio = audio.detach().to("cpu", torch.float32)
        out: list[torch.Tensor] = []
        for start in range(0, audio.shape[0], self._forward_chunk_size):
            batch = self._patchify_batch(audio[start:start + self._forward_chunk_size])
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            emb = self.model.encode_audio(batch, normalize=True)
            out.append(emb.float().cpu())
        if self._empty_cache and device.type == "cuda":
            torch.cuda.empty_cache()
        return torch.cat(out, dim=0)
