#!/usr/bin/env python3
"""Render WAVs from ``eval_batch_*.npz`` / archive ``.npz`` or HCP presets ``.json``
(weighted random subset).

Renders exactly like ``qd_explore.py`` (``qdexplore.synth.make_preset_renderer``):
Dexed via ``PresetRenderer`` with ``convert_to_mono=True``, no normalization,
``fadeout_in_sec=0.1``. Synth name, Dexed exclusions and audio settings
(sample rate, render length, MIDI note / velocity / duration) come from
``--config`` (default ``configs/base.yaml``); the audio CLI flags override them.

For HCP JSON, presets are converted to the used-parameter search space via
``ProcessHCPresets`` (convert, clip, round) before rendering.

WAVs and ``manifest.json`` are written to ``<directory of input>/render/`` by
default, or to ``--out`` when provided.

Requires ``DEXED_PATH`` in the environment (see ``.env.example``).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import warnings
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from scipy.io import wavfile
from tqdm import tqdm

from qdexplore.config import DEFAULT_CONFIG, PROJECT_ROOT, load_config
# qdexplore.synth must come first: importing it puts lib/ on sys.path.
from qdexplore.synth import PresetHelper, PresetRenderer, load_presets_json, make_preset_renderer
from utils.synth.hcp_processor import ProcessHCPresets  # noqa: E402

warnings.filterwarnings("ignore", message=".*stft with return_complex.*")
load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_SUBSET = 30000
DEFAULT_TAIL_EXPONENT = 1

_worker_renderer: PresetRenderer | None = None


def _json_to_preset_matrix(
    presets_dict: dict[int, dict],
    preset_helper: PresetHelper,
    *,
    sample_rate: int,
    render_duration: float,
    midi_note: int,
    midi_velocity: int,
    midi_duration: float,
) -> tuple[np.ndarray, list[int]]:
    """Convert HCP JSON presets to used-parameter matrix (convert, clip, round)."""
    preset_ids = list(presets_dict.keys())
    processor = ProcessHCPresets(
        preset_helper=preset_helper,
        render_duration_in_sec=render_duration,
        midi_note=midi_note,
        midi_velocity=midi_velocity,
        midi_duration_in_sec=midi_duration,
        sample_rate=sample_rate,
    )
    presets_t = processor._convert_to_tensor(presets_dict)
    processor._clip_continuous_parameters(presets_t)
    processor._round_discrete_parameters(presets_t)
    return np.asarray(presets_t, dtype=np.float64), preset_ids


def _sample_row_indices(
    n: int,
    k: int,
    rng: np.random.Generator,
    tail_exponent: float,
) -> np.ndarray:
    """Sample ``k`` row indices without replacement, biased toward later rows."""
    if k >= n:
        return np.arange(n, dtype=int)
    if tail_exponent <= 0:
        weights = np.ones(n, dtype=np.float64)
    else:
        weights = (np.arange(n, dtype=np.float64) + 1.0) ** tail_exponent
    probs = weights / weights.sum()
    return rng.choice(n, size=k, replace=False, p=probs)


def _init_render_worker(*renderer_args) -> None:
    global _worker_renderer
    _worker_renderer = make_preset_renderer(*renderer_args)


def _render_save_one(args: tuple) -> dict:
    """Render one row; write 16-bit PCM WAV. Returns manifest row dict."""
    param_idx, values, out_path = args
    assert _worker_renderer is not None
    _worker_renderer.set_parameters(param_idx, values)
    audio = _worker_renderer.render_note()
    y = np.asarray(audio, dtype=np.float64).squeeze()
    y = np.clip(y, -1.0, 1.0)
    pcm = (y * 32767.0).astype(np.int16)
    wavfile.write(str(out_path), _worker_renderer.sample_rate, pcm)
    return {"wav": out_path.name, "ok": True}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "input",
        type=Path,
        help="eval_batch_*.npz with presets, or HCP presets .json",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory for WAVs and manifest.json (default: <input_parent>/render/)",
    )

    ap.add_argument(
        "--subset",
        type=int,
        default=DEFAULT_SUBSET,
        help=f"Max number of presets to render (default {DEFAULT_SUBSET})",
    )
    ap.add_argument(
        "--tail-exponent",
        type=float,
        default=DEFAULT_TAIL_EXPONENT,
        help=(
            "Sampling bias toward later rows: weight ∝ (row+1)^exp "
            f"(0=uniform, default {DEFAULT_TAIL_EXPONENT})"
        ),
    )
    ap.add_argument("--seed", type=int, default=42, help="RNG for subset sampling")
    ap.add_argument(
        "--workers",
        type=int,
        default=min(max(1, (os.cpu_count() or 4) - 2), 16),
        help="Parallel render workers",
    )
    ap.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Config for synth exclusions + audio defaults (default configs/base.yaml)",
    )
    ap.add_argument("--sample-rate", type=int, default=None)
    ap.add_argument("--render-duration", type=float, default=None)
    ap.add_argument("--midi-note", type=int, default=None)
    ap.add_argument("--midi-velocity", type=int, default=None)
    ap.add_argument("--midi-duration", type=float, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    for flag, key, cast in (
        ("sample_rate", "sample_rate", int),
        ("render_duration", "render_duration", float),
        ("midi_note", "midi_note", int),
        ("midi_velocity", "midi_velocity", int),
        ("midi_duration", "midi_duration", float),
    ):
        if getattr(args, flag) is None:
            setattr(args, flag, cast(cfg[key]))

    dexed = os.environ.get("DEXED_PATH")
    if not dexed:
        raise SystemExit("DEXED_PATH is not set (add to .env or export it).")

    input_path = args.input.resolve()
    suffix = input_path.suffix.lower()
    if suffix == ".npz":
        input_type = "npz"
    elif suffix == ".json":
        input_type = "json"
    else:
        raise SystemExit(f"Unsupported input type {suffix!r}; expected .npz or .json")

    out_dir = (
        args.out.resolve()
        if args.out is not None
        else (input_path.parent / "render").resolve()
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {out_dir}")

    preset_helper = PresetHelper(
        synth_name=str(cfg["synth_name"]),
        parameters_to_exclude=tuple(cfg["dexed_exclusions"]),
    )
    param_idx = preset_helper.used_parameters_absolute_idx

    presets_dict: dict[int, dict] | None = None
    if input_type == "npz":
        with np.load(input_path) as z:
            presets = np.asarray(z["presets"], dtype=np.float64)
        all_row_ids = np.arange(len(presets), dtype=np.int64)
    else:
        presets_dict = load_presets_json(input_path)
        presets, preset_ids = _json_to_preset_matrix(
            presets_dict,
            preset_helper,
            sample_rate=args.sample_rate,
            render_duration=args.render_duration,
            midi_note=args.midi_note,
            midi_velocity=args.midi_velocity,
            midi_duration=args.midi_duration,
        )
        all_row_ids = np.asarray(preset_ids, dtype=np.int64)
        print(f"  Loaded JSON:  {len(presets_dict)} presets")

    valid = np.isfinite(presets).all(axis=1)
    orig_row = all_row_ids[valid]
    presets = presets[valid]

    rng = np.random.default_rng(args.seed)
    k = min(args.subset, len(presets))
    selected_f = _sample_row_indices(len(presets), k, rng, args.tail_exponent)

    print(f"  Valid rows:   {len(presets)}")
    print(f"  Rendering:    {len(selected_f)}  (tail exponent {args.tail_exponent})")

    tasks: list[tuple] = []
    manifest: list[dict] = []

    for i in selected_f:
        row_id = int(orig_row[i])
        stem = f"row_{row_id:06d}"
        tasks.append((param_idx, presets[i].tolist(), out_dir / f"{stem}.wav"))
        item: dict = {"wav": f"{stem}.wav"}
        if input_type == "npz":
            item["npz_row"] = row_id
        else:
            assert presets_dict is not None
            item["preset_id"] = row_id
            entry_meta = presets_dict[row_id].get("meta", {})
            if "name" in entry_meta:
                item["name"] = entry_meta["name"]
            if "labels" in entry_meta:
                item["labels"] = entry_meta["labels"]
        manifest.append(item)

    if not tasks:
        raise SystemExit("Nothing to render (no valid presets).")

    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(
        processes=args.workers,
        initializer=_init_render_worker,
        initargs=(
            dexed,
            args.sample_rate,
            args.render_duration,
            preset_helper.excl_parameters_idx,
            preset_helper.excl_parameters_val,
            args.midi_note,
            args.midi_velocity,
            args.midi_duration,
        ),
    ) as pool:
        for _ in tqdm(
            pool.imap_unordered(_render_save_one, tasks),
            total=len(tasks),
            desc="render wav",
            dynamic_ncols=True,
        ):
            pass

    meta = {
        "input": str(input_path),
        "input_type": input_type,
        "config": str(args.config),
        "out_dir": str(out_dir),
        "sample_rate": args.sample_rate,
        "render_duration": args.render_duration,
        "midi_note": args.midi_note,
        "midi_velocity": args.midi_velocity,
        "midi_duration": args.midi_duration,
        "convert_to_mono": True,
        "fadeout_sec": 0.1,
        "n_rendered": int(len(selected_f)),
        "n_valid": int(len(presets)),
        "subset": args.subset,
        "tail_exponent": args.tail_exponent,
        "seed": args.seed,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps({"meta": meta, "items": manifest}, indent=2), encoding="utf-8"
    )
    print(f"Wrote {len(tasks)} WAVs and manifest.json under {out_dir}")


if __name__ == "__main__":
    main()
