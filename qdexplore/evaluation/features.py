"""Audio feature extractor factory: ``audio_fe.type`` = ``clap`` | ``clap2``.

* ``clap``:  LAION-CLAP (``laion_clap``, HTSAT-tiny, 512-d), local checkpoint file.
* ``clap2``: LAION CLAP2 (OpenCLIP, hf-hub model id; dim depends on size).

The PCA (``pca_model_path`` / ``embedding_paths``) must be built from embeddings
of the *same* extractor; ``qdexplore.engine`` checks the dimensions match.
"""

from __future__ import annotations

from pathlib import Path

import torch

from qdexplore.config import PROJECT_ROOT


def resolve_device(cfg: dict) -> str:
    dev = cfg.get("device", "auto")
    if dev != "auto":
        return str(dev)
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def build_audio_fe(cfg: dict, device: str, sample_rate: int) -> torch.nn.Module:
    """Instantiate the configured audio feature extractor (``clap`` | ``clap2``)."""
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

    if fe_type == "clap2":
        from qdexplore.evaluation.clap2 import DEFAULT_CLAP2_MODEL, Clap2AudioFe

        fe = Clap2AudioFe(
            model=str(fe_cfg.get("clap2_model", DEFAULT_CLAP2_MODEL)),
            render_sample_rate=sample_rate,
            forward_chunk_size=int(fe_cfg.get("clap2_forward_chunk_size", 128)),
        )
        fe.to(device)
        fe.eval()
        return fe

    raise ValueError(
        f"Unknown audio_fe type: {fe_type!r}. Expected 'clap' or 'clap2' "
        "(mn04 was removed; see git history)."
    )
