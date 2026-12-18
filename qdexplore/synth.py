"""Vendored Dexed synth access: ``lib/`` path setup + renderer helpers.

``lib/`` holds third-party code that imports as top-level ``utils.*`` / ``src.*``
(see ``lib/README.md``); importing this module puts it on ``sys.path`` once.
Everything else in the package gets ``PresetHelper`` / ``PresetRenderer`` from here.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from qdexplore.config import PROJECT_ROOT

LIB_DIR = PROJECT_ROOT / "lib"
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))
os.environ.setdefault("PROJECT_ROOT", str(PROJECT_ROOT))

from utils.synth import PresetHelper, PresetRenderer  # noqa: E402

__all__ = ["LIB_DIR", "PresetHelper", "PresetRenderer", "load_presets_json", "make_preset_renderer"]


def load_presets_json(path: Path) -> dict[int, dict]:
    """Load an HCP presets ``.json`` (``{id: preset}``) with integer ids."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {int(k): v for k, v in data.items()}


def make_preset_renderer(
    synth_path: str,
    sample_rate: int,
    render_duration: float,
    excl_param_idx: list[int],
    excl_param_val: list[float],
    midi_note: int,
    midi_velocity: int,
    midi_duration: float,
) -> PresetRenderer:
    """Mono, un-normalized renderer with excluded params pinned (one per worker)."""
    renderer = PresetRenderer(
        synth_path=synth_path,
        sample_rate=sample_rate,
        render_duration_in_sec=render_duration,
        convert_to_mono=True,
        normalize_audio=False,
        fadeout_in_sec=0.1,
    )
    renderer.set_parameters(excl_param_idx, excl_param_val)
    renderer.set_midi_parameters(midi_note, midi_velocity, midi_duration)
    return renderer
