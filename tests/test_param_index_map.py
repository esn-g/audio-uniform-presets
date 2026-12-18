"""Tests for the name-based internal -> plugin parameter index map (vendored renderer)."""

from __future__ import annotations

import numpy as np
import pytest

import qdexplore.synth  # noqa: F401  (puts lib/ on sys.path)

pytest.importorskip("dawdreamer")
from src.data.synths import dexed  # noqa: E402
from utils.synth.preset_renderer import build_param_index_map  # noqa: E402


def _dexed_like_plugin(extra_slot_at: int = 3) -> list[dict]:
    """Plugin parameter list in Dexed's DawDreamer layout: uppercase names, an extra
    'MonoMode' slot, 'middle_c' exposed as 'TRANSPOSE', trailing MIDI CC entries."""
    names = [p.name.replace("_", " ").upper() for p in dexed.SYNTH_PARAMETERS]
    names = ["TRANSPOSE" if n == "MIDDLE C" else n for n in names]
    names.insert(extra_slot_at, "MonoMode")
    names += [f"MIDI CC 1|{i}" for i in range(5)]
    return [{"index": i, "name": n} for i, n in enumerate(names)]


def test_reproduces_dexed_offset_layout():
    m = build_param_index_map(_dexed_like_plugin(), dexed.SYNTH_PARAMETERS)
    expected = np.array([i if i < 3 else i + 1 for i in range(len(dexed.SYNTH_PARAMETERS))])
    np.testing.assert_array_equal(m, expected)


def test_follows_names_when_layout_changes():
    m = build_param_index_map(_dexed_like_plugin(extra_slot_at=0), dexed.SYNTH_PARAMETERS)
    np.testing.assert_array_equal(m, np.arange(len(dexed.SYNTH_PARAMETERS)) + 1)


def test_missing_parameter_raises():
    plugin = [d for d in _dexed_like_plugin() if d["name"] != "ALGORITHM"]
    with pytest.raises(RuntimeError, match="'algorithm'.*0 matches"):
        build_param_index_map(plugin, dexed.SYNTH_PARAMETERS)


def test_ambiguous_parameter_raises():
    plugin = _dexed_like_plugin()
    plugin.append({"index": len(plugin), "name": "Feedback"})
    with pytest.raises(RuntimeError, match="'feedback'.*2 matches"):
        build_param_index_map(plugin, dexed.SYNTH_PARAMETERS)
