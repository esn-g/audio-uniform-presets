"""
Module used to render VST3 presets from arbitrary synths.
"""

import re
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence
from urllib.parse import unquote, urlparse
from urllib.request import url2pathname
import dawdreamer as daw
import numpy as np

# Internal parameter names (src/data/synths/dexed.py) that the plugin reports under
# another name. Keys and values are compared after `_normalize_param_name`.
DEXED_PARAM_ALIASES: Dict[str, str] = {"middle_c": "transpose"}


def _normalize_param_name(name: str) -> str:
    """'OP1 EG RATE 1' / 'op1_eg_rate_1' -> 'op1_eg_rate_1' (lowercase, non-alnum runs -> '_')."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def build_param_index_map(
    plugin_params: Sequence[Mapping],
    synth_parameters: Sequence,
    aliases: Mapping[str, str] = DEXED_PARAM_ALIASES,
) -> np.ndarray:
    """Map internal parameter indices to the plugin's automatable indices, by name.

    Replaces a hard-coded offset (Dexed's DawDreamer list has an extra "MonoMode"
    slot at index 3 that the internal table lacks, shifting everything after it).
    Matching by name makes the mapping independent of the plugin file name and
    fails loudly if the loaded plugin build does not expose exactly one parameter
    for every internal one.

    Args:
        plugin_params: ``plugin.get_parameters_description()`` (dicts with ``index``, ``name``).
        synth_parameters: ``SynthParameter`` sequence (``.index``, ``.name``).
        aliases: internal name -> plugin name, for parameters named differently.

    Returns:
        int array ``m`` with ``m[internal_index] == plugin_index``.
    """
    by_name: Dict[str, List[int]] = {}
    for d in plugin_params:
        by_name.setdefault(_normalize_param_name(d["name"]), []).append(int(d["index"]))
    norm_aliases = {_normalize_param_name(k): _normalize_param_name(v) for k, v in aliases.items()}

    index_map = np.full(max(p.index for p in synth_parameters) + 1, -1, dtype=np.int64)
    problems = []
    for p in synth_parameters:
        key = _normalize_param_name(p.name)
        hits = by_name.get(norm_aliases.get(key, key), [])
        if len(hits) != 1:
            problems.append(f"{p.name!r} (internal {p.index}): {len(hits)} matches")
        else:
            index_map[p.index] = hits[0]
    if problems:
        raise RuntimeError(
            "Synth parameter table does not match the loaded plugin's parameters: "
            + "; ".join(problems)
        )
    return index_map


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
        synth_parameters: Optional[Sequence] = None,
    ):
        """
        `synth_parameters`: internal ``SynthParameter`` table whose ``.index`` values
        callers pass to `set_parameters` / `get_parameters`. Defaults to the Dexed
        table (``src.data.synths.dexed``), the only vendored synth. Indices are
        translated to the plugin's own by parameter name (`build_param_index_map`).
        """
        ### Paths and name related member variables
        self.synth_path = str(synth_path)
        self.synth_uri = self._to_plugin_uri(self.synth_path)
        self.synth_name = self._plugin_name_from_path_or_uri(self.synth_path)

        ### DawDreamer related member variables
        self.sample_rate = sample_rate
        self.render_duration_in_sec = render_duration_in_sec
        self.engine = daw.RenderEngine(self.sample_rate, block_size=128)  # pylint: disable=E1101
        self.synth = self._make_plugin_processor_with_fallbacks()
        graph = [(self.synth, [])]
        self.engine.load_graph(graph)

        if synth_parameters is None:
            from src.data.synths import dexed

            synth_parameters = dexed.SYNTH_PARAMETERS
        # internal parameter index -> plugin automatable index
        self._plugin_index = build_param_index_map(
            self.synth.get_parameters_description(), synth_parameters
        )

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
            self.synth.set_parameter(int(self._plugin_index[idx]), val)

    def get_parameters(self, params_idx: Sequence[int]) -> List[float]:
        """
        Args
        - `params_idx` (Optional[List[int]]): indices of the parameters to retrieve.
        """
        out = []
        for idx in params_idx:
            out.append(self.synth.get_parameter(int(self._plugin_index[idx])))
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
