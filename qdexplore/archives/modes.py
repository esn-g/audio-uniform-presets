"""Archive factory + save/seed helpers for ``qd_explore.py``.

Search modes are pure archive configuration — ranking, selection and restarts
live in pyribs ``EvolutionStrategyEmitter`` (see ``qdexplore.emitters.operators``):

  * ``ns``      — ``BoundedProximityArchive``; default ``local_competition=False``
                  (diversity only, zero objective). With ranker ``2imp``,
                  ``local_competition=True`` is enabled automatically so the
                  ranker receives ``add_info["value"]``; objectives stay zero.
  * ``nslc``    — ``BoundedProximityArchive(local_competition=True)``,
                  objective = pitch*loudness quality.
  * ``ns-cvt``   — single elitist ``CVTArchive`` (random centroids), diversity-only
                  zero objective; rankers ``2imp`` / ``imp`` / ``rd``.
  * ``cma-mae`` — annealed ``CVTArchive`` (iteration) + elitist ``CVTArchive``
                  (result), random centroids, Fontaine & Nikolaidis 2023;
                  objective = pitch*loudness quality.
  * ``dds``     — ``DensityArchive`` (KDE) for ranking + a
                  ``BoundedProximityArchive`` result store (diversity only),
                  so DDS runs produce the same npz format as ns runs.

``save_archive`` / ``seed_archive`` operate on whichever archive stores elites
(``archives.store``) and persist presets/objectives/measures/clap/audible npz.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ribs.archives import ArchiveBase, DensityArchive

from qdexplore.archives.proximity import BoundedProximityArchive
from qdexplore.archives.cvt import get_or_make_centroids, make_cvt_archive
from qdexplore.evaluation.features import resolve_device
from qdexplore.evaluation.multi_device import resolve_fe_devices
from qdexplore.runio import atomic_save_npz, npz_field

MODES = ("ns", "nslc", "ns-cvt", "cma-mae", "dds")

#: Rankers allowed per mode. `imp`/`2imp` need `add_info["value"]`, which the
#: proximity archive only returns with local competition; `rd`/`nov` don't use
#: objectives; `density` needs `add_info["density"]` from DensityArchive.
ALLOWED_RANKERS = {
    "ns": ("nov", "rd", "2imp"),
    "nslc": ("2imp", "2rd", "nslc"),
    "ns-cvt": ("2imp", "imp", "rd"),
    "cma-mae": ("imp", "2imp"),
    "dds": ("density",),
}

DEFAULT_RANKERS = {
    "ns": "nov",
    "nslc": "2imp",
    "ns-cvt": "2imp",
    "cma-mae": "imp",
    "dds": "density",
}

IMPROVEMENT_RANKERS = frozenset({"imp", "2imp", "2rd", "nslc"})


def ranker_needs_local_competition(ranker: str) -> bool:
    """Whether the proximity archive must use local competition for this ranker."""
    return ranker in IMPROVEMENT_RANKERS


def mode_uses_quality(mode: str) -> bool:
    return mode in ("nslc", "cma-mae")


def resolve_ranker(mode: str, ranker: str | None) -> str:
    """Default + validate the ranker name for a mode."""
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}. Expected one of {MODES}.")
    if ranker is None or ranker == "":
        return DEFAULT_RANKERS[mode]
    ranker = str(ranker).lower()
    if ranker not in ALLOWED_RANKERS[mode]:
        raise ValueError(
            f"Ranker {ranker!r} is not valid for mode {mode!r}; "
            f"allowed: {ALLOWED_RANKERS[mode]}"
        )
    return ranker


# ===================================================================
# DDS: DensityArchive with emitter-restart support
# ===================================================================

class DensityArchiveWithRestarts(DensityArchive):
    """``DensityArchive`` usable as the ranking archive of an ES emitter.

    ``DensityArchive`` stores no elites and reports ``solution_dim=0``, but
    ``EvolutionStrategyEmitter`` needs ``solution_dim`` / ``dtypes`` at
    construction and ``sample_elites`` on restarts. Delegate those to the
    elite-storing result archive, and ignore extra fields (clap/audible) that
    the Scheduler forwards to both archives.
    """

    def __init__(self, *, store_archive: ArchiveBase, **kwargs) -> None:
        super().__init__(**kwargs)
        self._store_archive = store_archive
        self._solution_dim = store_archive.solution_dim

    @property
    def dtypes(self) -> dict:
        return self._store_archive.dtypes

    def sample_elites(self, n: int):
        if len(self._store_archive) == 0:
            return {
                "solution": self._rng.uniform(
                    0.1, 0.9, size=(n, self._solution_dim)
                ),
            }
        return self._store_archive.sample_elites(n)

    def add(self, solution, objective, measures, **fields):
        # Extra fields are for the result store only; the density buffer keeps
        # measures alone.
        return super().add(solution, objective, measures)


# ===================================================================
# Factory
# ===================================================================

@dataclass
class ModeArchives:
    """Ranking archive + optional result archive for one run."""

    mode: str
    archive: ArchiveBase
    result_archive: ArchiveBase | None = None

    @property
    def store(self) -> ArchiveBase:
        """The archive that actually stores elites (save/seed target)."""
        return self.result_archive if self.result_archive is not None else self.archive


def _quality_extra_fields(embedding_dim: int | None = None, *, uses_quality: bool = False) -> dict:
    fields: dict = {
        "audible": (1, np.int8),
        "lufs": (1, np.float32),
    }
    if embedding_dim is not None:
        fields = {
            "clap": (int(embedding_dim), np.float32),
            **fields,
        }
    if uses_quality:
        fields["pitch_hz"] = (1, np.float32)
    return fields


def _proximity_extra_fields(embedding_dim: int | None, *, uses_quality: bool = False) -> dict:
    return _quality_extra_fields(embedding_dim, uses_quality=uses_quality)


def _make_proximity(
    *,
    solution_dim: int,
    measure_dim: int,
    embedding_dim: int | None,
    measure_ranges,
    cfg: dict,
    local_competition: bool,
    uses_quality: bool,
    seed: int,
) -> BoundedProximityArchive:
    knn_devices = resolve_fe_devices(cfg.get("knn_devices"), resolve_device(cfg))
    print(f"  k-NN: exact search on {', '.join(knn_devices)}")
    return BoundedProximityArchive(
        measure_ranges=measure_ranges,
        knn_devices=knn_devices,
        knn_chunk_rows=int(cfg.get("knn_chunk_rows", 65536)),
        solution_dim=solution_dim,
        measure_dim=measure_dim,
        k_neighbors=int(cfg["k_neighbors"]),
        novelty_threshold=float(cfg["novelty_threshold"]),
        local_competition=local_competition,
        extra_fields=_proximity_extra_fields(embedding_dim, uses_quality=uses_quality),
        # Measures that are the (float32) embedding itself gain nothing from float64.
        measures_dtype=np.float32 if embedding_dim is None else np.float64,
        seed=seed,
    )


def _cvt_extra_fields(embedding_dim: int | None, cfg: dict, *, uses_quality: bool) -> dict:
    extra_fields = _quality_extra_fields(uses_quality=uses_quality)
    if embedding_dim is not None and bool(cfg.get("store_clap", True)):
        extra_fields["clap"] = (int(embedding_dim), np.float32)
    return extra_fields


def _make_elitist_cvt(
    *,
    solution_dim: int,
    measure_ranges,
    cfg: dict,
    centroid_dir: Path,
    embedding_dim: int | None,
    uses_quality: bool,
    seed: int,
    safe_restart: bool,
):
    centroids_path = get_or_make_centroids(
        Path(centroid_dir),
        n_cells=int(cfg["cvt_cells"]),
        measure_ranges=measure_ranges,
        seed=int(cfg.get("cvt_seed", seed)),
    )
    return make_cvt_archive(
        solution_dim=solution_dim,
        measure_ranges=measure_ranges,
        centroids_path=centroids_path,
        extra_fields=_cvt_extra_fields(embedding_dim, cfg, uses_quality=uses_quality),
        nearest_neighbors=str(cfg.get("cvt_nearest_neighbors", "scipy_kd_tree")),
        chunk_size=cfg.get("cvt_chunk_size"),
        seed=seed,
        learning_rate=None,
        threshold_min=None,
        safe_restart=safe_restart,
    )


def make_archives(
    mode: str,
    *,
    solution_dim: int,
    measure_dim: int,
    embedding_dim: int | None,
    measure_ranges,
    cfg: dict,
    centroid_dir: Path,
    seed: int = 42,
    ranker: str | None = None,
) -> ModeArchives:
    """Build the (ranking, result) archives for a mode from config.

    ``embedding_dim=None`` leaves out the ``clap`` field: with ``measure_space: clap``
    the measures already are the embedding.
    """
    mode = mode.lower()
    uses_quality = mode_uses_quality(mode)
    ranker = resolve_ranker(mode, ranker)

    if mode in ("ns", "nslc"):
        local_competition = mode == "nslc" or (
            mode == "ns" and ranker_needs_local_competition(ranker)
        )
        archive = _make_proximity(
            solution_dim=solution_dim,
            measure_dim=measure_dim,
            embedding_dim=embedding_dim,
            measure_ranges=measure_ranges,
            cfg=cfg,
            local_competition=local_competition,
            uses_quality=uses_quality,
            seed=seed,
        )
        return ModeArchives(mode=mode, archive=archive)

    if mode == "ns-cvt":
        archive = _make_elitist_cvt(
            solution_dim=solution_dim,
            measure_ranges=measure_ranges,
            cfg=cfg,
            centroid_dir=centroid_dir,
            embedding_dim=embedding_dim,
            uses_quality=False,
            seed=seed,
            safe_restart=True,
        )
        return ModeArchives(mode=mode, archive=archive)

    if mode == "cma-mae":
        extra_fields = _cvt_extra_fields(embedding_dim, cfg, uses_quality=uses_quality)
        centroids_path = get_or_make_centroids(
            Path(centroid_dir),
            n_cells=int(cfg["cvt_cells"]),
            measure_ranges=measure_ranges,
            seed=int(cfg.get("cvt_seed", seed)),
        )
        cvt_kwargs = dict(
            solution_dim=solution_dim,
            measure_ranges=measure_ranges,
            centroids_path=centroids_path,
            extra_fields=extra_fields,
            nearest_neighbors=str(cfg.get("cvt_nearest_neighbors", "scipy_kd_tree")),
            chunk_size=cfg.get("cvt_chunk_size"),
            seed=seed,
        )
        archive = make_cvt_archive(
            **cvt_kwargs,
            learning_rate=float(cfg.get("cvt_learning_rate", 0.01)),
            threshold_min=float(cfg.get("cvt_threshold_min", 0.0)),
            safe_restart=True,
        )
        result = make_cvt_archive(
            **cvt_kwargs,
            learning_rate=None,
            threshold_min=None,
        )
        return ModeArchives(mode=mode, archive=archive, result_archive=result)

    if mode == "dds":
        result = _make_proximity(
            solution_dim=solution_dim,
            measure_dim=measure_dim,
            embedding_dim=embedding_dim,
            measure_ranges=measure_ranges,
            cfg=cfg,
            local_competition=False,
            uses_quality=False,
            seed=seed,
        )
        archive = DensityArchiveWithRestarts(
            store_archive=result,
            measure_dim=measure_dim,
            buffer_size=int(cfg.get("dds_buffer_size", 10000)),
            density_method="kde",
            bandwidth=float(cfg["dds_bandwidth"]),
            seed=seed,
        )
        return ModeArchives(mode=mode, archive=archive, result_archive=result)

    raise ValueError(f"Unknown mode {mode!r}. Expected one of {MODES}.")


# ===================================================================
# Save / seed helpers (operate on the elite-storing archive)
# ===================================================================

_OPTIONAL_FIELDS = ("clap", "audible", "lufs", "pitch_hz")


def stored_data(store: ArchiveBase) -> dict[str, np.ndarray]:
    """Solutions/objectives/measures (+clap/audible/lufs/pitch_hz if stored) of all elites."""
    field_names = ["solution", "objective", "measures"]
    field_names += [f for f in _OPTIONAL_FIELDS if f in store.field_list]
    d = store.data(field_names, return_type="dict")
    out = {
        "presets": np.asarray(d["solution"]),
        "objectives": np.asarray(d["objective"]),
        "measures": np.asarray(d["measures"]),
    }
    if "clap" in d:
        out["clap"] = np.asarray(d["clap"])
    if "audible" in d:
        out["audible"] = np.asarray(d["audible"], dtype=np.int8).reshape(-1)
    if "lufs" in d:
        out["lufs"] = np.asarray(d["lufs"], dtype=np.float32).reshape(-1)
    if "pitch_hz" in d:
        out["pitch_hz"] = np.asarray(d["pitch_hz"], dtype=np.float32).reshape(-1)
    return out


def save_archive(
    store: ArchiveBase,
    output_dir: Path,
    tag: str,
    metadata: dict[str, np.ndarray] | None = None,
) -> Path:
    """Write ``archive_<tag>.npz``: elite arrays + ``metadata`` (e.g. ``parameter_spec``)."""
    data = {k: npz_field(v) for k, v in stored_data(store).items()}
    clash = set(data) & set(metadata or {})
    if clash:
        raise ValueError(f"metadata keys clash with archive fields: {sorted(clash)}")
    return atomic_save_npz(
        Path(output_dir) / f"archive_{tag}.npz",
        compressed=False,
        **data,
        **(metadata or {}),
    )


def _audible_field(audible, n: int) -> np.ndarray:
    out = np.asarray(audible, dtype=np.int8).reshape(n, -1)
    if out.shape != (n, 1):
        raise ValueError(f"audible shape {out.shape} != ({n}, 1)")
    return out


def archive_add_fields(
    store: ArchiveBase,
    *,
    embeddings: np.ndarray | None,
    audible: np.ndarray | None,
    lufs: np.ndarray | None = None,
    pitch_hz: np.ndarray | None = None,
    n: int,
) -> dict[str, np.ndarray]:
    """Extra-field kwargs matching what ``store`` declares."""
    fields: dict[str, np.ndarray] = {}
    if "clap" in store.field_list:
        if embeddings is None:
            # Legacy start archives may lack clap; zero-fill with the stored dim.
            clap_dim = int(store._store.field_desc["clap"][0][0])
            clap = np.zeros((n, clap_dim), dtype=np.float32)
        else:
            clap = np.asarray(embeddings, dtype=np.float32)
        fields["clap"] = clap
    if "audible" in store.field_list:
        if audible is None:
            audible = np.zeros(n, dtype=np.int8)
        fields["audible"] = _audible_field(audible, n)
    if "lufs" in store.field_list:
        val = np.full(n, np.nan, dtype=np.float32) if lufs is None else np.asarray(lufs, dtype=np.float32)
        fields["lufs"] = val.reshape(n, 1)
    if "pitch_hz" in store.field_list:
        val = np.full(n, np.nan, dtype=np.float32) if pitch_hz is None else np.asarray(pitch_hz, dtype=np.float32)
        fields["pitch_hz"] = val.reshape(n, 1)
    return fields


def load_start_archive_npz(path: str | Path) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None,
]:
    """Read a start archive (see ``scripts/handcrafted_seed.py``).

    Returns ``(presets, objectives, measures, clap, audible)``; ``clap`` and
    ``audible`` are ``None`` when the file does not carry them.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path) as z:
        presets = np.asarray(z["presets"], dtype=np.float64)
        objectives = np.asarray(z["objectives"], dtype=np.float64).ravel()
        measures = np.asarray(z["measures"], dtype=np.float64)
        clap = np.asarray(z["clap"], dtype=np.float32) if "clap" in z else None
        audible = np.asarray(z["audible"], dtype=np.int8).reshape(-1) if "audible" in z else None
    return presets, objectives, measures, clap, audible


def seed_archive(
    store: ArchiveBase,
    *,
    solutions: np.ndarray,
    objectives: np.ndarray | None,
    measures: np.ndarray,
    clap: np.ndarray | None = None,
    audible: np.ndarray | None = None,
) -> int:
    """Warm-start ``store`` with rows from a start archive; returns #added."""
    n = len(solutions)
    if objectives is None:
        objectives = np.zeros(n, dtype=np.float64)
    fields = archive_add_fields(store, embeddings=clap, audible=audible, n=n)
    add_info = store.add(
        solution=np.asarray(solutions, dtype=np.float64),
        objective=np.asarray(objectives, dtype=np.float64),
        measures=np.asarray(measures, dtype=np.float64),
        **fields,
    )
    return int(np.sum(np.asarray(add_info["status"]) > 0))


def seed_mode_archives(
    archives: ModeArchives,
    *,
    solutions: np.ndarray,
    objectives: np.ndarray | None,
    measures: np.ndarray,
    clap: np.ndarray | None = None,
    audible: np.ndarray | None = None,
) -> int:
    """Warm-start elite store(s). CMA-MAE seeds both iteration and result CVTs."""
    n_added = seed_archive(
        archives.store,
        solutions=solutions,
        objectives=objectives,
        measures=measures,
        clap=clap,
        audible=audible,
    )
    if archives.mode == "cma-mae" and archives.result_archive is not None:
        seed_archive(
            archives.archive,
            solutions=solutions,
            objectives=objectives,
            measures=measures,
            clap=clap,
            audible=audible,
        )
    return n_added
