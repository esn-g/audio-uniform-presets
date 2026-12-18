"""Audio feature extractor factory (CLAP only)."""

from __future__ import annotations

from pathlib import Path

import torch

from qdexplore.config import PROJECT_ROOT


def build_audio_fe(cfg: dict, device: str, sample_rate: int) -> torch.nn.Module:
    """Instantiate the configured audio feature extractor (only ``clap``)."""
    fe_cfg = cfg.get("audio_fe", {}) or {}
    fe_type = fe_cfg.get("type", "clap")

    if fe_type == "clap":
        from qdexplore.evaluation.clap import ClapAudioFe

        ckpt = fe_cfg["clap_checkpoint"]
        ckpt_path = Path(ckpt) if Path(ckpt).is_absolute() else PROJECT_ROOT / ckpt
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

    raise ValueError(
        f"Unknown audio_fe type: {fe_type!r}. Only 'clap' is supported "
        "(mn04 was removed; see git history)."
    )
