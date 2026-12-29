"""QD encoding-space explorer.

A single, config-driven engine for exploring CLAP audio embedding space (PCA-reduced
or full, see ``measure_space``) with Quality-Diversity. One run = one ``(mode, operator, ranker)``
cell:

    mode     in {ns, nslc, ns-cvt, cma-mae, dds}   (archives/modes.py)
    operator in {cma, catcma, random, uniform}    (emitters/operators.py)
    ranker   in {nov, rd, 2imp, 2rd, imp, density, ...} (pyribs rankers)

The loop is a plain pyribs Scheduler loop:

    for iteration:
        solutions = scheduler.ask()
        result    = render_engine.evaluate(solutions)
        objective = pitch*loudness quality (nslc / cma-mae) or zeros (diversity-only)
        add_info  = tell_with_info(scheduler, objective, result.measures,
                                   clap=..., audible=...)
        log(...)

``tell_with_info`` replicates ``Scheduler.tell`` but returns the archive
``add_info`` so per-iteration metrics (n_new, density, ...) can be logged.

Archives are persisted via ``runio.atomic_save_npz`` to the user-owned
``output_dir`` (run the container as ``--user $(id -u):$(id -g)``).
SIGINT/SIGTERM are turned into a single clean save by ``runio.GracefulKiller``.

Usage:
    python3 qd_explore.py --config configs/experiments/ns/ns_cma_nov.yaml

The previous engines (``lehman.py`` / ``novelty_search.py``) were removed; see git history.
"""

from __future__ import annotations

import argparse
import os

# Reduce cuda:0 fragmentation when CLAP (main) and crepe (pool) share a node.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import time
import warnings
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

warnings.filterwarnings("ignore", message=".*stft with return_complex.*")
warnings.filterwarnings("ignore", message=".*torch.cuda.amp.autocast.*")

from ribs.schedulers import Scheduler

from qdexplore.archives.modes import (
    ModeArchives,
    archive_add_fields,
    load_start_archive_npz,
    make_archives,
    mode_uses_quality,
    resolve_ranker,
    save_archive,
    seed_mode_archives,
)
from qdexplore.config import PROJECT_ROOT, load_config
from qdexplore.emitters.operators import make_emitters
from qdexplore.evaluation.features import build_audio_fe, resolve_device
from qdexplore.evaluation.pca import get_or_train_pca
from qdexplore.evaluation.quality import QualityConfig, combined_quality
from qdexplore.evaluation.render import RenderEngine
from qdexplore.params import ParamSpace, remove_excluded_categories
from qdexplore.runio import GracefulKiller, IterationLogger, TimingTracker
from qdexplore.synth import PresetHelper, parameter_spec

SCRIPT_DIR = PROJECT_ROOT
load_dotenv(PROJECT_ROOT / ".env")


# ===================================================================
# Scheduler tell with add_info capture
# ===================================================================

def tell_with_info(
    scheduler: Scheduler,
    objective: np.ndarray | None,
    measures: np.ndarray,
    timings: dict[str, float] | None = None,
    **fields: np.ndarray,
) -> dict:
    """``Scheduler.tell`` replica that returns the ranking archive's add_info.

    Identical to :meth:`ribs.schedulers.Scheduler.tell` (batch add mode), except
    the ``add_info`` dict from ``archive.add`` is returned for logging. If
    ``timings`` is given, the seconds spent in ``archive_add`` (grows with the
    archive) and ``emitter_tell`` (does not) are written to it.
    """
    if scheduler._last_called != "ask":
        raise RuntimeError("tell_with_info() was called without calling ask().")
    scheduler._last_called = "tell"

    data = scheduler._validate_tell_data(
        {"objective": objective, "measures": measures, **fields}
    )
    t_start = time.time()
    add_info = scheduler._add_to_archives(data)
    t_added = time.time()

    pos = 0
    for emitter, n in zip(scheduler._emitters, scheduler._num_emitted, strict=True):
        end = pos + n
        emitter.tell(
            **{name: None if arr is None else arr[pos:end] for name, arr in data.items()},
            add_info={name: arr[pos:end] for name, arr in add_info.items()},
        )
        pos = end
    if timings is not None:
        timings.update(archive_add=t_added - t_start, emitter_tell=time.time() - t_added)
    return add_info


# ===================================================================
# Run
# ===================================================================

def run(cfg: dict) -> None:
    mode_name = str(cfg["mode"]).lower()
    operator_name = str(cfg["operator"]).lower()
    ranker_name = resolve_ranker(mode_name, cfg.get("ranker"))
    uses_quality = mode_uses_quality(mode_name)
    seed = int(cfg.get("seed", 42))
    device = resolve_device(cfg)

    n_workers = cfg.get("n_workers")
    n_workers = int(n_workers) if n_workers else max(1, min((os.cpu_count() or 8) - 4, 32))

    run_name = cfg.get("run_name") or f"{mode_name}_{operator_name}_{ranker_name}"
    output_dir = (SCRIPT_DIR / cfg.get("output_dir", "results") / run_name)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== QD explorer: mode={mode_name} operator={operator_name} ranker={ranker_name} ===")
    print(f"Device: {device} | workers: {n_workers} | out: {output_dir}\n")

    # 1. PCA (skipped when searching the full embedding space) ------------
    measure_space = str(cfg.get("measure_space", "pca")).lower()
    if measure_space not in ("pca", "clap"):
        raise ValueError(f"measure_space must be 'pca' or 'clap', got {measure_space!r}")
    pca = None
    if measure_space == "pca":
        measure_dim = int(cfg["n_pca_dims"])
        pca_path = SCRIPT_DIR / cfg["pca_model_path"]
        embedding_paths = [str(SCRIPT_DIR / p if not os.path.isabs(p) else p)
                           for p in cfg["embedding_paths"]]
        pca, measure_ranges = get_or_train_pca(pca_path, embedding_paths, measure_dim)

    # 2. Synth ------------------------------------------------------------
    preset_helper = PresetHelper(str(cfg["synth_name"]), tuple(cfg["dexed_exclusions"]))
    param_spec = parameter_spec(preset_helper)  # metadata stored in every saved archive
    space = ParamSpace.from_preset_helper(preset_helper)
    n_params = preset_helper.num_used_parameters
    print(f"Used params: {n_params} (continuous={space.n_continuous}, "
          f"categorical={space.n_categorical})")

    # 3. Audio FE (embedding dim for archive CLAP storage) ----------------
    fe_type = (cfg.get("audio_fe", {}) or {}).get("type", "clap")
    print(f"Loading {fe_type.upper()} audio model on {device}...")
    audio_fe = build_audio_fe(cfg, device, int(cfg["sample_rate"]))
    embedding_dim = int(audio_fe.out_features)
    if pca is None:
        # Embeddings are L2-normalized, so every coordinate lies in [-1, 1].
        measure_dim = embedding_dim
        measure_ranges = [(-1.0, 1.0)] * measure_dim
    else:
        pca_in = int(getattr(pca, "n_features_in_", embedding_dim))
        if pca_in != embedding_dim:
            raise ValueError(
                f"PCA at {pca_path} expects {pca_in}-d embeddings but audio_fe "
                f"type={fe_type!r} produces {embedding_dim}-d. Build the PCA "
                "from embeddings of the same extractor (scripts/embed_wavs.py, then "
                "scripts/build_pca.py) and point pca_model_path / embedding_paths at it."
            )
    print(f"Measure space: {measure_space} ({measure_dim}-d)")
    param_spec["measure_space"] = np.array(measure_space)

    # 4. Archives ---------------------------------------------------------
    archives = make_archives(
        mode_name,
        solution_dim=n_params,
        measure_dim=measure_dim,
        embedding_dim=None if pca is None else embedding_dim,
        measure_ranges=measure_ranges,
        cfg=cfg,
        centroid_dir=SCRIPT_DIR / cfg.get("centroid_dir", "data/centroids"),
        seed=seed,
        ranker=ranker_name,
    )
    qcfg = QualityConfig.from_dict(cfg.get("quality"))

    # 5. Render engine ----------------------------------------------------
    render_engine = RenderEngine(
        cfg=cfg,
        preset_helper=preset_helper,
        pca=pca,
        audio_fe=audio_fe,
        device=device,
        n_workers=n_workers,
        sample_rate=int(cfg["sample_rate"]),
        render_duration=float(cfg["render_duration"]),
        midi_note=int(cfg["midi_note"]),
        midi_velocity=int(cfg["midi_velocity"]),
        midi_duration=float(cfg["midi_duration"]),
        compute_quality=uses_quality,
        quality_cfg=qcfg,
        audible_lufs_threshold=float(qcfg.audible_lufs_threshold),
    )

    # 6. Optional start-archive seeding (before emitters so x0 can use it) -
    x0_pool = _maybe_seed(cfg, archives, measure_space, measure_dim)

    # 7. Emitters + scheduler ---------------------------------------------
    emitters = make_emitters(
        operator_name,
        archive=archives.archive,
        store_archive=archives.store,
        space=space,
        n_emitters=int(cfg["n_emitters"]),
        batch_size=int(cfg["batch_size"]),
        sigma0=float(cfg["sigma0"]),
        mutation_sigma=float(cfg.get("mutation_sigma", 0.05)),
        cat_mutation_prob=float(cfg.get("cat_mutation_prob", 0.2)),
        ranker=ranker_name,
        selection_rule=str(cfg.get("selection_rule", "mu")),
        restart_rule=cfg.get("restart_rule", "no_improvement"),
        bounded=not bool(cfg.get("cma_unbounded", True)),
        x0_pool=x0_pool,
        seed=seed,
    )
    scheduler = Scheduler(
        archives.archive, emitters, result_archive=archives.result_archive,
    )
    logger = IterationLogger(output_dir, stem="metrics")
    timing = TimingTracker(int(cfg.get("timing_every", 0) or 0))

    # 8. Search loop ------------------------------------------------------
    n_iterations = int(cfg["n_iterations"])
    log_every = int(cfg.get("log_every", 1))
    checkpoint_every = int(cfg.get("checkpoint_every", 1000))
    audible_lufs_threshold = float(qcfg.audible_lufs_threshold)
    t0 = time.time()
    itr = 0

    print(f"\nStarting: {n_iterations} iters, mode={mode_name}, "
          f"operator={operator_name}, ranker={ranker_name}\n")
    if timing.enabled:
        print(f"Timing breakdown will print every {timing.print_every} iterations.\n")
    with GracefulKiller() as killer:
        try:
            for itr in range(1, n_iterations + 1):
                t_iter0 = time.time()

                t_stage = time.time()
                solutions = scheduler.ask()
                # In-place on the scheduler's own array, so the archive stores what is rendered.
                # Dexed does not clamp: out-of-range values (cma) can give NaN audio.
                np.clip(solutions, 0.0, 1.0, out=solutions)
                remove_excluded_categories(solutions, space)
                ask_s = time.time() - t_stage

                result = render_engine.evaluate(solutions)

                t_stage = time.time()
                if uses_quality:
                    quality, _ = combined_quality(
                        result.pitch_hz,
                        result.lufs,
                        qcfg,
                    )
                    objective = np.asarray(quality, dtype=np.float64)
                else:
                    # Diversity-only: archives treat missing objectives as 0;
                    # pass zeros so emitter-side validation stays happy.
                    quality = None
                    objective = np.zeros(len(solutions), dtype=np.float64)
                quality_s = time.time() - t_stage

                t_stage = time.time()
                store_size_before = len(archives.store)
                fields = archive_add_fields(
                    archives.store,
                    embeddings=result.embeddings,
                    audible=result.audible,
                    lufs=result.lufs,
                    pitch_hz=result.pitch_hz if uses_quality else None,
                    n=len(solutions),
                )
                tell_parts: dict[str, float] = {}
                add_info = tell_with_info(
                    scheduler, objective, result.measures, timings=tell_parts, **fields,
                )
                tell_s = time.time() - t_stage

                timing.add(
                    ask=ask_s,
                    render=result.render_s,
                    features=result.feature_s,
                    pitch=result.pitch_s,
                    quality=quality_s,
                    tell=tell_s,
                    **tell_parts,
                    total=time.time() - t_iter0,
                )
                timing.maybe_print(itr)

                if itr % log_every == 0 or itr == 1:
                    # ES emitters count restarts (internal stop or
                    # no_improvement); random/uniform baselines report 0.
                    total_restarts = sum(getattr(e, "restarts", 0) for e in emitters)
                    _log_iteration(
                        logger, itr, t0, mode_name, archives, add_info,
                        store_size_before, quality, result.audible,
                        audible_lufs_threshold, total_restarts, n_iterations,
                    )

                if checkpoint_every > 0 and itr % checkpoint_every == 0 and itr < n_iterations:
                    save_archive(archives.store, output_dir, f"{mode_name}_iter{itr}", param_spec)

                if killer.stop:
                    print(f"  Stopping after iteration {itr}.", flush=True)
                    break
        except KeyboardInterrupt:
            print("\nKeyboardInterrupt — saving once, then shutting down...")
        finally:
            # Persist before tearing down the pool (terminate() can block on
            # stuck DawDreamer renders).
            print("  Saving final archive...", flush=True)
            save_archive(archives.store, output_dir, f"{mode_name}_final", param_spec)
            print("  Stopping render pool...", flush=True)
            render_engine.close()

    elapsed = time.time() - t0
    print(f"\nDone! mode={mode_name} operator={operator_name} ranker={ranker_name} | "
          f"{len(archives.store)} elites | {itr} iters | {elapsed:.0f}s")


def _maybe_seed(
    cfg: dict, archives: ModeArchives, measure_space: str, measure_dim: int,
) -> np.ndarray | None:
    """Seed the elite store from a start archive; returns presets for ES x0."""
    sap = cfg.get("start_archive_path")
    if not sap:
        return None
    path = SCRIPT_DIR / sap
    if not path.is_file():
        print(f"No start archive at {path} — cold start.")
        return None
    presets, objectives, measures, clap, audible = load_start_archive_npz(path)
    if measure_space == "clap" and clap is not None:
        measures = clap  # e.g. an archive from a PCA run
    if measures.shape[1] != measure_dim:
        raise ValueError(
            f"Start archive {path} has {measures.shape[1]}-d measures but this run "
            f"(measure_space: {measure_space}) needs {measure_dim}-d."
        )
    n_added = seed_mode_archives(
        archives,
        solutions=presets,
        objectives=objectives,
        measures=measures,
        clap=clap,
        audible=audible,
    )
    print(f"Seeded {archives.mode} store with {n_added}/{len(presets)} "
          f"start-archive rows from {path.name}")
    return np.asarray(presets, dtype=np.float64)


def _log_iteration(
    logger, itr, t0, mode_name, archives, add_info, store_size_before,
    quality, audible, audible_lufs_threshold, total_restarts, n_iterations,
) -> None:
    elapsed = time.time() - t0
    audible = np.asarray(audible, dtype=bool)
    n_audible = int(np.sum(audible))
    store_size = len(archives.store)

    if mode_name == "dds":
        # DensityArchive reports status=2 for everything; count real store adds.
        n_new = store_size - store_size_before
    else:
        n_new = int(np.sum(np.asarray(add_info["status"]) > 0))

    row = {
        "iter": itr,
        "time_s": round(elapsed, 1),
        "n_new": n_new,
        "n_audible": n_audible,
        "restarts": int(total_restarts),  # cumulative, summed over all emitters
        "audible_lufs_threshold": audible_lufs_threshold,
    }
    extra = ""

    if mode_name == "ns":
        row["archive_size"] = store_size
    elif mode_name == "nslc":
        stats = archives.archive.stats
        row["archive_size"] = store_size
        row["total_quality"] = float(stats.qd_score) if stats.qd_score is not None else 0.0
        row["mean_quality"] = float(np.nanmean(quality)) if quality is not None else None
        extra = f" | q {row['mean_quality']:.3f}" if row["mean_quality"] is not None else ""
    elif mode_name == "ns-cvt":
        stats = archives.store.stats
        row["archive_size"] = store_size
        row["qd_score"] = float(stats.qd_score) if stats.qd_score is not None else 0.0
        row["coverage"] = float(stats.coverage) if stats.coverage is not None else 0.0
        extra = f" | qd {row['qd_score']:.2f} | cov {row['coverage']:.2e}"
    elif mode_name == "cma-mae":
        # QD metrics from the elitist result archive (paper evaluation setup).
        stats = archives.store.stats
        row["archive_size"] = store_size
        row["qd_score"] = float(stats.qd_score) if stats.qd_score is not None else 0.0
        row["coverage"] = float(stats.coverage) if stats.coverage is not None else 0.0
        row["best_objective"] = (
            float(stats.obj_max) if stats.obj_max is not None else None
        )
        row["mean_quality"] = float(np.nanmean(quality)) if quality is not None else None
        extra = (f" | qd {row['qd_score']:.2f} | cov {row['coverage']:.2e}"
                 + (f" | q {row['mean_quality']:.3f}" if row["mean_quality"] is not None else ""))
    elif mode_name == "dds":
        row["archive_size"] = store_size
        density = np.asarray(add_info.get("density", []), dtype=np.float64)
        row["mean_batch_density"] = float(density.mean()) if density.size else None
        if row["mean_batch_density"] is not None:
            extra = f" | dens {row['mean_batch_density']:.3g}"

    logger.log(row)
    size_str = f"size {store_size:>6d} | " if "archive_size" in row else ""
    print(
        f"  iter {itr:>5d}/{n_iterations} | "
        f"{size_str}new {n_new:>4d} | audible {n_audible:>4d} | "
        f"rst {row['restarts']:>4d}{extra} | "
        f"time {elapsed:>6.0f}s",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="QD encoding-space explorer.")
    ap.add_argument(
        "--config", type=Path,
        default=SCRIPT_DIR / "configs" / "experiments" / "ns" / "ns_cma_nov.yaml",
        help="Path to an experiment YAML (may `extends:` configs/base.yaml).",
    )
    args = ap.parse_args()
    cfg = load_config(args.config)
    run(cfg)


if __name__ == "__main__":
    main()
