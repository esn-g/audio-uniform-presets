"""
Module used to render VST3 presets from arbitrary synths.
"""

import os
from pathlib import Path
from typing import List, Optional, Sequence
from urllib.parse import unquote, urlparse
from urllib.request import url2pathname
import dawdreamer as daw
import numpy as np

# DawDreamer exposes an extra "MonoMode" automatable parameter at index 3; `SynthParameter` /
# hcp_preset numbering has no slot there (MASTER TUNE ADJ is at 3). Indices >= 3 are therefore +1
# in DawDreamer's list. See zsounds/data_about_dexed/automatable_params.txt vs hcp_preset.
_DEXED_DAWDREAMER_MONO_MODE_INDEX = 3


def dexed_internal_index_to_dawdreamer(idx: int) -> int:
    """Map legacy Dexed parameter index (as in `src/data/synths/dexed.py`) to DawDreamer automatable index."""
    if idx < _DEXED_DAWDREAMER_MONO_MODE_INDEX:
        return idx
    return idx + 1


def dexed_dawdreamer_index_to_internal(idx: int) -> int:
    """Inverse of `dexed_internal_index_to_dawdreamer` for reads from the plugin."""
    if idx <= _DEXED_DAWDREAMER_MONO_MODE_INDEX:
        return idx
    return idx - 1


class PresetRenderer:
    """
    Class to rendered audio presets using DawDreamer.
    """

    def __init__(
        self,
        synth_path: str,
        sample_rate: int = 44_100,
        render_duration_in_sec: float = 4,
        fadeout_in_sec: float = 0.1,
        convert_to_mono: bool = True,
        normalize_audio: bool = False,
    ):
        ### Paths and name related member variables
        self.synth_path = str(synth_path)
        self.synth_uri = self._to_plugin_uri(self.synth_path)
        self.synth_name = self._plugin_name_from_path_or_uri(self.synth_path)
        self._dexed_dawdreamer_index_map = self.synth_name.lower() == "dexed"

        ### DawDreamer related member variables
        self.sample_rate = sample_rate
        self.render_duration_in_sec = render_duration_in_sec
        self.engine = daw.RenderEngine(self.sample_rate, block_size=128)  # pylint: disable=E1101
        self.synth = self._make_plugin_processor_with_fallbacks()
        graph = [(self.synth, [])]
        self.engine.load_graph(graph)

        ### MIDI related member variables
        self.midi_note: int = None
        self.midi_velocity: int = None
        self.midi_duration_in_sec: float = None

        ### Rendering related member variables
        # fadeout
        self.fadeout_in_sec = fadeout_in_sec
        self._fadeout_len = int(self.sample_rate * self.fadeout_in_sec)
        # avoid multiplication with an empty array (from linspace) if fadeout_in_sec \neq 0
        if self._fadeout_len > 0:
            self._fadeout = np.linspace(1, 0, self._fadeout_len)
        else:  # hard-coding if fadeout_duration_s = 0
            self._fadeout = 1.0

        # export to mono
        self.convert_to_mono = convert_to_mono

        # normalize
        self.normalize_audio = normalize_audio

    @staticmethod
    def _is_uri(path_or_uri: str) -> bool:
        parsed = urlparse(path_or_uri)
        return bool(parsed.scheme and parsed.netloc) or parsed.scheme == "file"

    @staticmethod
    def _to_plugin_uri(path_or_uri: str) -> str:
        """Return a URI string for DawDreamer plugin loading."""
        if PresetRenderer._is_uri(path_or_uri):
            return path_or_uri
        return Path(path_or_uri).expanduser().resolve().as_uri()

    @staticmethod
    def _plugin_name_from_path_or_uri(path_or_uri: str) -> str:
        """Extract plugin name from a filesystem path or URI."""
        if PresetRenderer._is_uri(path_or_uri):
            parsed = urlparse(path_or_uri)
            return Path(parsed.path).stem
        return Path(path_or_uri).stem

    @staticmethod
    def _path_from_uri(uri: str) -> str:
        """Convert file URI to a filesystem path string."""
        parsed = urlparse(uri)
        return url2pathname(unquote(parsed.path))

    def _make_plugin_processor_with_fallbacks(self):
        """Try multiple plugin path formats for DawDreamer compatibility."""
        candidates = []

        # 1) expanded filesystem path
        if not self._is_uri(self.synth_path):
            expanded_path = str(Path(self.synth_path).expanduser().resolve())
            candidates.append(("path", expanded_path))

        # 2) file URI
        candidates.append(("uri", self.synth_uri))

        # Expanded filesystem path fallback for backwards compatibility.
        if not self._is_uri(self.synth_path):
            expanded_path = str(Path(self.synth_path).expanduser().resolve())
            candidates.append(("path", expanded_path))

        # Decoded URI-path fallback is only useful when input itself was a URI.
        if self._is_uri(self.synth_path):
            candidates.append(("uri-path", self._path_from_uri(self.synth_uri)))

        last_exc: Optional[Exception] = None
        tried = []
        for mode, plugin_ref in candidates:
            tried.append(f"{mode}={plugin_ref}")
            try:
                return self.engine.make_plugin_processor(self.synth_name, plugin_ref)
            except Exception as exc:  # noqa: BLE001
                last_exc = exc

        tried_msg = " | ".join(tried)
        raise RuntimeError(
            "Failed to load plugin in DawDreamer with all known path formats. "
            f"Plugin='{self.synth_name}', tried: {tried_msg}. "
            f"Last error: {last_exc}"
        ) from last_exc

    @property
    def midi_params(self):
        """
        Get the instance's midi note.

        Returns: midi note as tuple (note: int, velocity: int, duration_in_sec: float).
        """
        return (self.midi_note, self.midi_velocity, self.midi_duration_in_sec)

    def set_parameters(self, params_idx: Sequence[int], params_val: Sequence[float]) -> None:
        """
        Args
        - `params_idx` (List[int]): List of indices for each parameter.
        - `params_val` (List[float]): List of values for each parameter.
        """
        # individually set each parameters since DawDreamer does not accept
        # list of tuples (param_idx, value)
        for idx, val in zip(params_idx, params_val):
            daw_idx = dexed_internal_index_to_dawdreamer(idx) if self._dexed_dawdreamer_index_map else idx
            self.synth.set_parameter(daw_idx, val)

    def get_parameters(self, params_idx: Sequence[int]) -> List[float]:
        """
        Args
        - `params_idx` (Optional[List[int]]): indices of the parameters to retrieve.
        """
        out = []
        for idx in params_idx:
            daw_idx = dexed_internal_index_to_dawdreamer(idx) if self._dexed_dawdreamer_index_map else idx
            out.append(self.synth.get_parameter(daw_idx))
        return out

    def set_midi_parameters(
        self,
        midi_note: int = 60,
        midi_velocity: int = 100,
        midi_duration_in_sec: float = 1.0,
    ):
        """Set the instance's midi note."""
        self.midi_note = midi_note
        self.midi_velocity = midi_velocity
        self.midi_duration_in_sec = midi_duration_in_sec

    def render_note(self) -> Sequence:
        """
        Renders a midi note (for the currently set patch) and returns the generated audio as ndarray.
        """
        if self.midi_note is None:
            raise ValueError("No midi note has been set yet. Please use `set_midi_note()` first.")

        # graph = [(self.synth, [])] # done once when initializing the class
        # self.engine.load_graph(graph) # done once when initializing the class
        self.synth.add_midi_note(60, 0, 0, 0.01)
        self.engine.render(0.01)  # FIXME: to clear audio buffer  (for long release, delay, etc.)
        self.synth.add_midi_note(self.midi_note, self.midi_velocity, 0.01, self.midi_duration_in_sec)
        self.engine.render(self.render_duration_in_sec)
        # DawDreamer docs: get_audio() after render(); clear_midi() before the *next* render only.
        audio = self.engine.get_audio()
        self.synth.clear_midi()
        if self.convert_to_mono:
            audio = np.mean(audio, axis=0, keepdims=True)
        if self.normalize_audio:
            audio = audio / np.max(np.abs(audio))
        audio[..., -self._fadeout_len :] = audio[..., -self._fadeout_len :] * self._fadeout  # fadeout
        return audio


if __name__ == "__main__":
    print("breakpoint me!")
