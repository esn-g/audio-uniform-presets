#!/usr/bin/env python3
"""
Offline: build a warm-start archive ``.npz`` (presets, objectives, measures) for
``qd_explore.py`` (``start_archive_path`` in the config).

Measures are ``pca.transform(audio_embedding)`` using the **same** PCA joblib the
run uses (``pca_model_path``), so seeded rows land in the run's measure space.

Usage (reads all paths, synth name and exclusions from the same YAML as qd_explore.py;
``extends:`` chains are resolved):

    python3 scripts/handcrafted_seed.py --config configs/base.yaml

Any flag (``--out``, ``--pca-joblib``, ``--embeddings-pkl``) overrides the config value when specified.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

import joblib
import numpy as np
import torch
from sklearn.decomposition import PCA

from qdexplore.config import DEFAULT_CONFIG, load_config, resolve_path
# qdexplore.synth must come first: importing it puts lib/ on sys.path.
from qdexplore.synth import PresetHelper, load_presets_json, parameter_spec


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

        from utils.synth.hcp_processor import ProcessHCPresets

        presets_dict = load_presets_json(handcrafted_json)
        synth_name, exclusions = preset_helper_ctor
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
) -> Path:
    """Build the start-archive NPZ (``presets``/``objectives``/``measures`` + ``param_*`` spec); return its path."""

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

    synth_name, exclusions = preset_helper_ctor
    spec = parameter_spec(PresetHelper(synth_name, tuple(exclusions)))
    n_cols, n_used = presets.shape[1], len(spec["param_included_idx"])
    if n_cols != n_used:
        raise ValueError(
            f"presets have {n_cols} columns but the configured exclusions leave {n_used} "
            "parameters; the source presets were built with a different exclusion list."
        )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        presets=np.asarray(presets, dtype=np.float64),
        objectives=np.asarray(objectives, dtype=np.float64),
        measures=np.asarray(measures, dtype=np.float64),
        **spec,
    )
    print(f"  [seed] Wrote {out_path}")
    return out_path


def _parse_argv(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build a warm-start archive .npz for qd_explore.py",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help=(
            "qd_explore YAML config (default configs/base.yaml; extends: is resolved). "
            "--out, --pca-joblib, --embeddings-pkl, synth name and exclusions "
            "are derived from it; individual flags still override."
        ),
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output .npz path (default: start_archive_path from config).",
    )
    p.add_argument(
        "--embeddings-pkl",
        type=Path,
        default=None,
        help="Audio embeddings .pkl (default: embedding_paths[0] from config).",
    )
    p.add_argument(
        "--pca-joblib",
        type=Path,
        default=None,
        help="PCA joblib matching the run (default: pca_model_path from config).",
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

    ns = p.parse_args(argv if argv is not None else sys.argv[1:])

    cfg = load_config(ns.config)
    print(f"  [seed] Loaded config: {ns.config}")

    if ns.out is None:
        sap = cfg.get("start_archive_path")
        if not sap:
            p.error("--out is required (or set start_archive_path in --config)")
        ns.out = resolve_path(sap)

    if ns.embeddings_pkl is None:
        eps = cfg.get("embedding_paths") or []
        if not eps:
            p.error("--embeddings-pkl is required (or set embedding_paths in --config)")
        ns.embeddings_pkl = resolve_path(eps[0])

    if ns.pca_joblib is None:
        ns.pca_joblib = resolve_path(cfg["pca_model_path"])

    # Stash the parsed config dict so main() can read exclusions from it.
    ns._cfg = cfg

    return ns


def main(argv: Sequence[str] | None = None) -> int:
    ns = _parse_argv(argv)
    cfg: dict = ns._cfg

    exclusions = tuple(cfg["dexed_exclusions"])
    synth_name = str(cfg["synth_name"])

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
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
