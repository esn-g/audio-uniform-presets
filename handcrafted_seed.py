#!/usr/bin/env python3
"""
Offline: build ``handcrafted_start_archive.npz`` (presets, objectives, measures) for :mod:`lehman`.

Measures are ``pca.transform(audio_embedding)`` using the **same** ``pca_model.joblib`` lehman loads.

Usage (recommended — reads all paths from the same YAML as qd_explore.py):

    python3 handcrafted_seed.py --config configs/base.yaml

Any flag (``--out``, ``--pca-joblib``, ``--embeddings-pkl``) overrides the config value when specified.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

import joblib
import numpy as np
import torch
from ribs.archives import CVTArchive, ProximityArchive
from sklearn.decomposition import PCA


def _setup_lib_path() -> Path:
    root = Path(__file__).resolve().parent
    lib = root / "lib"
    if str(lib) not in sys.path:
        sys.path.insert(0, str(lib))
    return root


def _load_presets_json(path: Path) -> dict[int, dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {int(k): v for k, v in data.items()}


def _load_pca(pca_joblib_path: Path) -> PCA:
    cached = joblib.load(pca_joblib_path)
    if isinstance(cached, dict) and "pca" in cached:
        return cached["pca"]
    raise ValueError(f"Expected joblib dict with 'pca' key: {pca_joblib_path}")


def stratified_indices_pca_pc1(
    projected: np.ndarray,
    *,
    k: int,
    rng: np.random.Generator,
    n_bins: int = 16,
) -> np.ndarray:
    """Pick ``k`` row indices stratified along PC1 (first column of ``projected``)."""
    N = projected.shape[0]
    if k >= N:
        return np.arange(N, dtype=np.int64)
    if k <= 0:
        raise ValueError("k must be positive")

    n_bins = int(np.clip(n_bins, 2, max(2, min(N, 64))))
    pc1 = np.asarray(projected[:, 0], dtype=np.float64)
    edges = np.quantile(pc1, np.linspace(0.0, 1.0, n_bins + 1))
    edges[0] -= np.finfo(pc1.dtype).resolution * 128
    edges[-1] += np.finfo(pc1.dtype).resolution * 128
    bins = np.digitize(pc1, edges[1:-1])
    bins = np.clip(bins, 0, n_bins - 1)
    ids_per_bin = [np.flatnonzero(bins == b) for b in range(n_bins)]

    counts = np.array([len(x) for x in ids_per_bin], dtype=np.int64)
    if int(counts.sum()) != N:
        raise RuntimeError("stratification bin assignment does not partition rows")

    ratios = counts.astype(np.float64) / N
    quotas = np.floor(k * ratios).astype(np.int64)
    deficit = k - int(quotas.sum())
    frac = k * ratios - quotas
    for _ in range(deficit):
        j = int(np.argmax(frac))
        quotas[j] += 1
        frac[j] -= 1.0

    chosen: list[int] = []
    for quota, avail in zip(quotas, ids_per_bin, strict=True):
        if quota <= 0:
            continue
        quota = min(quota, len(avail))
        pick = rng.choice(avail, size=quota, replace=False).tolist()
        chosen.extend(pick)

    deficit2 = k - len(chosen)
    if deficit2 > 0:
        pool_set = set(chosen)
        rest = np.array([i for i in range(N) if i not in pool_set], dtype=np.int64)
        take = min(deficit2, len(rest))
        if take > 0:
            extra = rng.choice(rest, size=take, replace=False).tolist()
            chosen.extend(int(x) for x in extra)
    elif deficit2 < 0:
        chosen = rng.choice(np.array(chosen, dtype=np.int64), size=k, replace=False).tolist()

    return np.array(chosen[:k], dtype=np.int64)


def build_handcrafted_start_arrays(
    *,
    handcrafted_json: Path | None,
    embeddings_pkl: Path,
    pca_joblib_path: Path,
    preset_helper_ctor: tuple[str, Iterable[str]],
    process_hcp_settings: dict[str, Any],
    max_rows: int,
    stratify_pca: bool,
    rng: np.random.Generator,
    n_strata_bins: int = 16,
    synth_parameters_pkl: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(presets, objectives, measures)`` in search space."""

    emb = torch.load(embeddings_pkl, map_location="cpu", weights_only=True)
    emb_np = np.asarray(emb, dtype=np.float32)
    if emb_np.ndim != 2:
        raise ValueError(f"Expected 2-D embeddings tensor, got {emb_np.shape}")
    N_emb = emb_np.shape[0]

    pca = _load_pca(Path(pca_joblib_path))

    shortcuts: Path | None = None
    if synth_parameters_pkl is not None and Path(synth_parameters_pkl).is_file():
        shortcuts = Path(synth_parameters_pkl)
    elif (embeddings_pkl.parent / "synth_parameters.pkl").is_file():
        shortcuts = embeddings_pkl.parent / "synth_parameters.pkl"

    processed: np.ndarray

    if shortcuts is not None:
        sp = torch.load(shortcuts, map_location="cpu", weights_only=True)
        arr = np.asarray(sp, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"synth_parameters must be (N, d), got {arr.shape}")
        if arr.shape[0] != N_emb:
            raise ValueError(f"synth_parameters rows {arr.shape[0]} != embeddings {N_emb}")
        processed = arr
    else:
        if handcrafted_json is None or not handcrafted_json.is_file():
            raise FileNotFoundError(
                "Either pass --handcrafted-json or place synth_parameters.pkl next to embeddings"
            )

        _setup_lib_path()
        from utils.synth.hcp_processor import ProcessHCPresets

        presets_dict = _load_presets_json(handcrafted_json)
        synth_name, exclusions = preset_helper_ctor
        from utils.synth import PresetHelper

        preset_helper = PresetHelper(synth_name, exclusions)
        ph = ProcessHCPresets(
            preset_helper,
            render_duration_in_sec=float(process_hcp_settings["render_duration_in_sec"]),
            midi_note=int(process_hcp_settings["midi_note"]),
            midi_velocity=int(process_hcp_settings["midi_velocity"]),
            midi_duration_in_sec=float(process_hcp_settings["midi_duration_in_sec"]),
            sample_rate=int(process_hcp_settings["sample_rate"]),
            rms_range=tuple(process_hcp_settings["rms_range"]),  # type: ignore[arg-type]
        )
        processed_t, _, _ = ph(presets_dict)
        if int(processed_t.shape[0]) != N_emb:
            raise ValueError(
                f"After ProcessHCPresets: presets {processed_t.shape[0]} != embeddings {N_emb}"
            )
        processed = np.asarray(processed_t, dtype=np.float64)

    raw = processed
    oob = np.logical_or(raw < 0.0, raw > 1.0)
    frac_oob = float(oob.mean()) if raw.size else 0.0
    print(f"  [seed] Fraction of coords outside [0,1] before clamp: {frac_oob:.6f}")

    clipped = np.clip(raw, 0.0, 1.0).astype(np.float64, copy=False)
    projected = pca.transform(emb_np)

    idx: np.ndarray
    if stratify_pca:
        idx = stratified_indices_pca_pc1(
            projected, k=min(max_rows, N_emb), rng=rng, n_bins=n_strata_bins
        )
        print(f"  [seed] Stratified subsample: {idx.size} indices ({n_strata_bins} PC1 bins)")
    else:
        idx = rng.choice(N_emb, size=min(max_rows, N_emb), replace=False)
        idx = np.sort(idx)
        print(f"  [seed] Uniform subsample: {idx.size} indices")

    presets = clipped[idx]
    measures = projected[idx].astype(np.float64, copy=False)
    objectives = np.ones(presets.shape[0], dtype=np.float64)
    print(f"  [seed] presets {presets.shape}, measures {measures.shape}")

    expected_d = getattr(pca, "n_components_", None)
    if expected_d is not None and measures.shape[1] != expected_d:
        raise ValueError(
            f"measures dims {measures.shape[1]} != pca.n_components_ {expected_d}"
        )

    return presets, objectives, measures


def build_handcrafted_start_npz(
    out_path: Path,
    *,
    handcrafted_json: Path | None,
    embeddings_pkl: Path,
    pca_joblib_path: Path,
    preset_helper_ctor: tuple[str, Iterable[str]],
    process_hcp_settings: dict[str, Any],
    max_rows: int = 1000,
    stratify_pca: bool = True,
    rng: np.random.Generator | None = None,
    n_strata_bins: int = 16,
    synth_parameters_pkl: Path | None = None,
    verify_sample: bool = False,
    verify_rows: int = 16,
) -> Path:
    """Build NPZ compatible with ``lehman`` archive keys; return written path."""

    rng = rng or np.random.default_rng(42)

    presets, objectives, measures = build_handcrafted_start_arrays(
        handcrafted_json=handcrafted_json,
        embeddings_pkl=embeddings_pkl,
        pca_joblib_path=pca_joblib_path,
        preset_helper_ctor=preset_helper_ctor,
        process_hcp_settings=process_hcp_settings,
        max_rows=max_rows,
        stratify_pca=stratify_pca,
        rng=rng,
        n_strata_bins=n_strata_bins,
        synth_parameters_pkl=synth_parameters_pkl,
    )

    if verify_sample and presets.shape[0] > 0:
        _print_postprocessor_mismatch_diag(
            presets,
            handcrafted_json.parent if handcrafted_json else Path("."),
            verify_rows=min(verify_rows, presets.shape[0]),
            rng=rng,
        )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        presets=np.asarray(presets, dtype=np.float64),
        objectives=np.asarray(objectives, dtype=np.float64),
        measures=np.asarray(measures, dtype=np.float64),
    )
    print(f"  [seed] Wrote {out_path}")
    return out_path


def _print_postprocessor_mismatch_diag(
    presets: np.ndarray,
    _cwd_hint: Path,
    *,
    verify_rows: int,
    rng: np.random.Generator,
) -> None:
    """Compare ``postprocessor(clip(row))`` vs ``postprocessor(row))`` — requires lehman module."""
    root = Path(__file__).resolve().parent
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "_lehman_run", root / "deprecated" / "lehman.py"
    )
    if spec is None or spec.loader is None:
        print("  [seed-verify] Cannot load lehman.py — skip.")
        return
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    preset_helper = mod.PresetHelper(mod.SYNTH_NAME, mod.DEXED_EXCLUSIONS)
    post = mod.ParamPostprocessor(preset_helper)
    sel = rng.choice(presets.shape[0], size=min(verify_rows, presets.shape[0]), replace=False)

    deltas = []
    for i in sel:
        row = presets[i].astype(np.float64, copy=False)
        clipped = np.clip(row, 0.0, 1.0)
        a = post(row)
        b = post(clipped)
        deltas.append(float(np.nanmax(np.abs(a - b))))
    mx = float(np.max(deltas)) if deltas else 0.0
    print(f"  [seed-verify] max ‖postprocessor(clip(row)) − postprocessor(row)‖∞ on sample: {mx:.6g}")


def load_start_archive_npz(
    path: str | Path,
    *,
    include_clap: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None,
]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path) as z:
        presets = np.asarray(z["presets"], dtype=np.float64)
        objectives = np.asarray(z["objectives"], dtype=np.float64).ravel()
        measures = np.asarray(z["measures"], dtype=np.float64)
        clap = np.asarray(z["clap"], dtype=np.float32) if "clap" in z else None
        audible = np.asarray(z["audible"], dtype=np.int8).reshape(-1) if "audible" in z else None
    if include_clap:
        return presets, objectives, measures, clap, audible
    return presets, objectives, measures


def apply_start_archive(
    archive: ProximityArchive,
    result_archive: CVTArchive,
    presets: np.ndarray,
    objectives: np.ndarray,
    measures: np.ndarray,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Insert batch into proximity + result archives."""

    presets = np.asarray(presets, dtype=np.float64)
    objectives = np.asarray(objectives, dtype=np.float64).ravel()
    measures = np.asarray(measures, dtype=np.float64)

    if presets.ndim != 2:
        raise ValueError(f"presets must be 2-D, got {presets.shape}")
    if measures.ndim != 2 or measures.shape[0] != presets.shape[0]:
        raise ValueError(f"measures {measures.shape} vs presets {presets.shape}")

    prox_info = archive.add(solution=presets, objective=objectives, measures=measures)
    cvt_info = result_archive.add(solution=presets, objective=objectives, measures=measures)

    n_prox = int(np.sum(np.asarray(prox_info["status"]) > 0))
    n_cvt = int(np.sum(np.asarray(cvt_info["status"]) > 0))

    attempted = presets.shape[0]
    print(
        f"  Start archive insert: proximity {n_prox}/{attempted}, "
        f"CVT {n_cvt}/{attempted}"
    )
    return prox_info, cvt_info


def _load_yaml_config(path: Path) -> dict:
    import yaml
    with open(path) as f:
        return yaml.safe_load(f)


def _parse_argv(argv: Sequence[str] | None) -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(
        description="Build handcrafted_start_archive.npz for lehman.py",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--config",
        type=Path,
        default=None,
        help=(
            "Path to a lehman YAML config (e.g. configs/default.yaml). "
            "When given, --out, --pca-joblib, --embeddings-pkl, and exclusions "
            "are derived from the config; individual flags still override."
        ),
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output .npz path (default: start_archive_path from config, or data/mn04/handcrafted_start_archive.npz).",
    )
    p.add_argument(
        "--embeddings-pkl",
        type=Path,
        default=None,
        help="audio_embeddings.pkl produced by embed_wav_embeddings.py (default: embedding_paths[0] from config).",
    )
    p.add_argument(
        "--pca-joblib",
        type=Path,
        default=None,
        help="pca_model.joblib that matches the lehman run (default: pca_model_path from config).",
    )
    p.add_argument(
        "--handcrafted-json",
        type=Path,
        default=None,
        help="If no synth_parameters.pkl beside embeddings",
    )
    p.add_argument(
        "--synth-parameters-pkl",
        type=Path,
        default=None,
        help="Optional: explicit synth_parameters.pkl",
    )
    p.add_argument("--max-rows", type=int, default=1000)
    p.add_argument(
        "--no-stratify",
        action="store_true",
        help="Uniform subsample instead of PCA-PC1 stratification",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--strata-bins", type=int, default=16)
    p.add_argument(
        "--verify-sample",
        action="store_true",
        help="After build, compare postprocessor(clip(row)) vs postprocessor(row)",
    )

    ns = p.parse_args(argv if argv is not None else sys.argv[1:])

    # Resolve config defaults for any flag not explicitly provided.
    root = Path(__file__).resolve().parent
    cfg: dict = {}
    if ns.config is not None:
        cfg = _load_yaml_config(ns.config)
        print(f"  [seed] Loaded config: {ns.config}")

    if ns.out is None:
        sap = cfg.get("start_archive_path")
        ns.out = (root / sap) if sap else (root / "data" / "mn04" / "handcrafted_start_archive.npz")

    if ns.embeddings_pkl is None:
        eps = cfg.get("embedding_paths", [])
        ns.embeddings_pkl = (root / eps[0]) if eps else None
        if ns.embeddings_pkl is None:
            p.error("--embeddings-pkl is required (or set embedding_paths in --config)")

    if ns.pca_joblib is None:
        pmp = cfg.get("pca_model_path")
        ns.pca_joblib = (root / pmp) if pmp else (root / "data" / "mn04" / "pca_model.joblib")

    # Stash the parsed config dict so main() can read exclusions from it.
    ns._cfg = cfg

    return ns


_DEFAULT_EXCLUSIONS = (
    "cutoff",
    "resonance",
    "output",
    "master_tune_adj",
    "*_key_sync",
    "middle_c",
    "*_switch",
    "*_break_point",
    "*_scale_depth",
    "*_key_scale",
    "*_rate_scaling",
    "*_key_velocity",
    "op1_eg_level_4",
    "op2_eg_level_4",
    "op3_eg_level_4",
    "op4_eg_level_4",
    "op5_eg_level_4",
    "op6_eg_level_4",
)


def main(argv: Sequence[str] | None = None) -> int:
    _setup_lib_path()

    ns = _parse_argv(argv)
    cfg: dict = getattr(ns, "_cfg", {})

    exclusions = tuple(cfg["dexed_exclusions"]) if cfg.get("dexed_exclusions") else _DEFAULT_EXCLUSIONS
    synth_name = cfg.get("synth_name", "dexed")

    rng = np.random.default_rng(ns.seed)

    process_hcp = {
        "render_duration_in_sec": float(cfg.get("render_duration", 5.0)),
        "midi_note": int(cfg.get("midi_note", 60)),
        "midi_velocity": int(cfg.get("midi_velocity", 100)),
        "midi_duration_in_sec": float(cfg.get("midi_duration", 2.0)),
        "sample_rate": int(cfg.get("sample_rate", 32_000)),
        "rms_range": (0.01, 1.0),
    }

    print(f"  [seed] out:          {ns.out}")
    print(f"  [seed] embeddings:   {ns.embeddings_pkl}")
    print(f"  [seed] pca_joblib:   {ns.pca_joblib}")
    print(f"  [seed] synth:        {synth_name}  ({len(exclusions)} exclusions)")

    build_handcrafted_start_npz(
        ns.out,
        handcrafted_json=ns.handcrafted_json,
        embeddings_pkl=ns.embeddings_pkl.resolve(),
        pca_joblib_path=ns.pca_joblib.resolve(),
        preset_helper_ctor=(synth_name, exclusions),
        process_hcp_settings=process_hcp,
        max_rows=max(1, int(ns.max_rows)),
        stratify_pca=not ns.no_stratify,
        rng=rng,
        n_strata_bins=max(2, int(ns.strata_bins)),
        synth_parameters_pkl=Path(ns.synth_parameters_pkl).resolve()
        if ns.synth_parameters_pkl
        else None,
        verify_sample=bool(ns.verify_sample),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
