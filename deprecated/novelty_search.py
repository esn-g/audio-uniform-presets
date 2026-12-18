"""
MAP-Elites (CMA-ME) search for generating a large, diverse population of Dexed
synthesizer presets. Diversity is measured in PCA-projected MN04 audio embedding
space via a CVT archive from pyribs.

Solution space:  synth parameter vectors  (n_used_params floats in [0, 1])
Measure space:   PCA-projected audio embeddings  (N_PCA_DIMS floats)
Objective:       RMS energy of the rendered audio  (higher = louder / non-silent)
"""

import multiprocessing
import os
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import torch
from dotenv import load_dotenv

warnings.filterwarnings("ignore", message=".*stft with return_complex.*")
#warnings.filterwarnings("ignore", message=".*one or more elements was resized.*")
warnings.filterwarnings("ignore", message=".*torch.cuda.amp.autocast.*")
#warnings.filterwarnings("ignore", message=".*During bounds handling.*")
from ribs.archives import CVTArchive
from ribs.emitters import EvolutionStrategyEmitter
from ribs.schedulers import Scheduler
from sklearn.decomposition import PCA

# ---------------------------------------------------------------------------
# Path setup – lib/ contains vendored copies of the sampling codebase modules
# we need: utils.synth, models.audio.efficientat, and src.data.synths.
#
# Stub packages for models and models.audio prevent their __init__.py from
# eagerly importing AudioMAE, PaSST, OpenL3, etc.
# ---------------------------------------------------------------------------
import types

LIB_DIR = Path(__file__).resolve().parent / "lib"
sys.path.insert(0, str(LIB_DIR))
os.environ.setdefault("PROJECT_ROOT", str(Path(__file__).resolve().parent))
load_dotenv()

for _pkg_name, _pkg_dir in [
    ("models",       LIB_DIR / "models"),
    ("models.audio", LIB_DIR / "models" / "audio"),
]:
    _stub = types.ModuleType(_pkg_name)
    _stub.__path__ = [str(_pkg_dir)]
    _stub.__package__ = _pkg_name
    sys.modules[_pkg_name] = _stub

from models.audio.efficientat.efficientat_wrapper import mn04  # noqa: E402
from utils.synth import PresetHelper, PresetRenderer  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
N_PCA_DIMS = 12  # 8 gives ~0.92 explained variance

SYNTH_NAME = "dexed"
DEXED_EXCLUSIONS = (
    "cutoff", "resonance", "output", "master_tune_adj",
    "*_key_sync", "middle_c", "*_switch", "*_break_point",
    "*_scale_depth", "*_key_scale", "*_rate_scaling", "*_key_velocity",
)

SAMPLE_RATE = 32_000  # mn04 requires 32 kHz
RENDER_DURATION = 5.0
MIDI_NOTE = 60
MIDI_VELOCITY = 100
MIDI_DURATION = 2.0
RMS_THRESHOLD = 0.01

# Parallelism
N_WORKERS = min(os.cpu_count() - 4, 32)

# pyribs hyper-parameters
N_CVT_CELLS = 15_000
N_EMITTERS = 20     # more emitters means more diversity but requires smaller batch size
BATCH_SIZE = 36
SIGMA0 = 0.2
N_ITERATIONS = 1000
N_RANDOM_PER_ITER = 200  # random solutions injected each iteration for exploration
LOG_EVERY = 1
CHECKPOINT_EVERY = 100

# Paths
SCRIPT_DIR = Path(__file__).parent
PCA_MODEL_PATH = SCRIPT_DIR / "pca_model.joblib"
OUTPUT_DIR = SCRIPT_DIR / "results"
RESUME_FROM = None  # set to a path like OUTPUT_DIR / "archive_final.npz" to warm-start

SAMPLING_DATA = SCRIPT_DIR.parent / "sampling" / "data" / "datasets" / "eval"
EMBEDDING_PATHS = [
    str(SAMPLING_DATA / "dexed_mn04_eval_v1/audio_embeddings.pkl"),
    str(SAMPLING_DATA / "dexed_mn04_size=30000_seed=10_test_v1/audio_embeddings.pkl"),
    str(SAMPLING_DATA / "dexed_mn04_size=30000_seed=600_test_v1/audio_embeddings.pkl"),
]

if torch.backends.mps.is_available():
    DEVICE = "mps"
elif torch.cuda.is_available():
    DEVICE = "cuda"
else:
    DEVICE = "cpu"


# ===================================================================
# PCA utilities
# ===================================================================

def load_embeddings(paths: list[str]) -> np.ndarray:
    """Load and concatenate audio embeddings saved by torch.save()."""
    arrays = []
    for path in paths:
        emb = torch.load(path, map_location="cpu", weights_only=True).numpy()
        print(f"  {Path(path).parent.name}: {emb.shape}")
        arrays.append(emb)
    combined = np.concatenate(arrays, axis=0)
    print(f"  Combined: {combined.shape}")
    return combined


def train_pca(embeddings: np.ndarray, n_dims: int) -> PCA:
    pca = PCA(n_components=n_dims)
    pca.fit(embeddings)
    print(f"  Explained variance ratio: {pca.explained_variance_ratio_}")
    print(f"  Total explained variance: {pca.explained_variance_ratio_.sum():.4f}")
    return pca


def compute_measure_ranges(
    pca: PCA, embeddings: np.ndarray,
) -> list[tuple[float, float]]:
    """Compute archive measure ranges from seed embeddings + padding."""
    projected = pca.transform(embeddings)
    span = projected.max(axis=0) - projected.min(axis=0)
    padding = 0.5 * span
    ranges = list(zip(
        projected.min(axis=0) - padding,
        projected.max(axis=0) + padding,
    ))
    return ranges


def get_or_train_pca() -> tuple[PCA, list[tuple[float, float]]]:
    """Load cached PCA + measure ranges, or train from seed embeddings.

    Returns (pca, measure_ranges).  On the server the cache always exists;
    locally it trains and caches on first run.
    """
    if PCA_MODEL_PATH.exists():
        print(f"Loading PCA from {PCA_MODEL_PATH}")
        cached = joblib.load(PCA_MODEL_PATH)
        if isinstance(cached, dict):
            return cached["pca"], cached["ranges"]
        # Legacy format: bare PCA object without ranges — retrain
        print("  Legacy cache (no ranges), retraining...")

    print("Training PCA on seed embeddings...")
    embeddings = load_embeddings(EMBEDDING_PATHS)
    pca = train_pca(embeddings, N_PCA_DIMS)
    ranges = compute_measure_ranges(pca, embeddings)
    joblib.dump({"pca": pca, "ranges": ranges}, PCA_MODEL_PATH)
    print(f"PCA + ranges saved to {PCA_MODEL_PATH}")
    return pca, ranges


# ===================================================================
# Synth parameter post-processing (vectorized)
# ===================================================================

class ParamPostprocessor:
    """Precomputes per-parameter metadata so clip_and_discretize is fast."""

    def __init__(self, preset_helper: PresetHelper):
        self.n_params = preset_helper.num_used_parameters
        self.continuous_idx = []
        self.continuous_lo = []
        self.continuous_hi = []
        self.discrete_idx = []
        self.discrete_values = []  # list of 1-D arrays

        for i, p in enumerate(preset_helper.used_parameters):
            if p.type == "num" and p.cardinality == -1:
                self.continuous_idx.append(i)
                self.continuous_lo.append(p.interval[0])
                self.continuous_hi.append(p.interval[1])
            else:
                self.discrete_idx.append(i)
                self.discrete_values.append(np.array(p.cat_values))

        self.continuous_idx = np.array(self.continuous_idx, dtype=int)
        self.continuous_lo = np.array(self.continuous_lo)
        self.continuous_hi = np.array(self.continuous_hi)
        self.discrete_idx = np.array(self.discrete_idx, dtype=int)

    def __call__(self, raw_params: np.ndarray) -> np.ndarray:
        """Clip continuous params to interval, snap discrete to nearest valid value.

        Works on a single (n_params,) vector or a batch (batch, n_params).
        """
        out = np.clip(raw_params, 0.0, 1.0)
        if out.ndim == 1:
            out = out[np.newaxis, :]

        if len(self.continuous_idx):
            out[:, self.continuous_idx] = np.clip(
                out[:, self.continuous_idx], self.continuous_lo, self.continuous_hi
            )
        for idx, values in zip(self.discrete_idx, self.discrete_values):
            col = out[:, idx]
            nearest = np.argmin(np.abs(col[:, None] - values[None, :]), axis=1)
            out[:, idx] = values[nearest]

        return out.squeeze(axis=0) if raw_params.ndim == 1 else out


# ===================================================================
# Multiprocessing render workers
# ===================================================================

_worker_renderer: PresetRenderer | None = None


def _init_render_worker(
    synth_path: str,
    sample_rate: int,
    render_duration: float,
    excl_param_idx: list[int],
    excl_param_val: list[float],
    midi_note: int,
    midi_velocity: int,
    midi_duration: float,
) -> None:
    """Called once per worker process to create its own PresetRenderer."""
    global _worker_renderer
    _worker_renderer = PresetRenderer(
        synth_path=synth_path,
        sample_rate=sample_rate,
        render_duration_in_sec=render_duration,
        # Same as sampling/generate_data._JsonPresetRenderDataset (+ Dexed dawdreamer index map).
        convert_to_mono=True,
        normalize_audio=False,
        fadeout_in_sec=0.1,
    )
    _worker_renderer.set_parameters(excl_param_idx, excl_param_val)
    _worker_renderer.set_midi_parameters(midi_note, midi_velocity, midi_duration)


def _render_one(args: tuple) -> tuple[float, np.ndarray | None]:
    """Render a single preset in a worker process.

    Args:
        args: (param_indices, param_values) tuple.

    Returns:
        (rms, audio) where audio is None if silent.
    """
    param_idx, param_values = args
    _worker_renderer.set_parameters(param_idx, param_values)
    audio = _worker_renderer.render_note()  # (1, n_samples)
    rms = float(np.sqrt(np.mean(audio ** 2)))
    if rms < RMS_THRESHOLD:
        return (rms, None)
    return (rms, audio)


def create_render_pool(preset_helper: PresetHelper) -> multiprocessing.Pool:
    """Create a multiprocessing pool of DawDreamer render workers."""
    pool = multiprocessing.Pool(
        processes=N_WORKERS,
        initializer=_init_render_worker,
        initargs=(
            os.environ["DEXED_PATH"],
            SAMPLE_RATE,
            RENDER_DURATION,
            preset_helper.excl_parameters_idx,
            preset_helper.excl_parameters_val,
            MIDI_NOTE,
            MIDI_VELOCITY,
            MIDI_DURATION,
        ),
    )
    return pool


# ===================================================================
# Evaluation (parallel render → batch embed on GPU → batch PCA)
# ===================================================================

def evaluate_batch(
    solutions: np.ndarray,
    pool: multiprocessing.Pool,
    audio_fe: torch.nn.Module,
    pca: PCA,
    postprocessor: ParamPostprocessor,
    preset_helper: PresetHelper,
    device: str,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Evaluate a batch of candidate preset vectors.

    Phase 1 (rendering) is parallelized across N_WORKERS CPU processes.
    Phase 2 (MN04 embedding) runs as a single batched forward pass on GPU.
    Phase 3 (PCA projection) is a single vectorized call.

    Returns (objectives, measures).
    """
    n = len(solutions)
    param_idx = preset_helper.used_parameters_absolute_idx
    objectives = np.zeros(n)
    measures = np.zeros((n, N_PCA_DIMS))

    # --- Phase 1: parallel render -------------------------------------------
    all_params = postprocessor(solutions)
    work_items = [(param_idx, all_params[i].tolist()) for i in range(n)]
    results = pool.map(_render_one, work_items)

    audio_list: list[np.ndarray] = []
    audio_indices: list[int] = []
    for i, (rms, audio) in enumerate(results):
        if audio is None:
            continue
        objectives[i] = 1.0  # rms: same quality for all audible → focus on diversity
        audio_list.append(audio)
        audio_indices.append(i)

    if not audio_list:
        return objectives, measures, len(audio_list)

    # --- Phase 2: batch MN04 embedding on GPU --------------------------------
    audio_batch = torch.from_numpy(np.stack(audio_list, axis=0)).float().to(device)
    with torch.no_grad():
        embeddings = audio_fe(audio_batch).cpu().numpy()  # (k, 192)

    # --- Phase 3: batch PCA projection ---------------------------------------
    projected = pca.transform(embeddings)  # (k, N_PCA_DIMS)
    for j, sol_idx in enumerate(audio_indices):
        measures[sol_idx] = projected[j]

    return objectives, measures, len(audio_list)


# ===================================================================
# Result saving
# ===================================================================

def save_results(archive: CVTArchive, tag: str) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = archive.data(return_type="pandas")

    path = OUTPUT_DIR / f"archive_{tag}.npz"
    np.savez(
        path,
        presets=df.get_field("solution"),
        objectives=df.get_field("objective"),
        measures=df.get_field("measures"),
    )
    print(f"  Saved {len(df)} presets → {path}")


def load_archive(archive: CVTArchive, path: str | Path) -> None:
    """Seed an archive with elites from a previous run's .npz checkpoint."""
    data = np.load(path)
    result = archive.add(data["presets"], data["objectives"], data["measures"])
    n_added = np.sum(result["status"] > 0)
    print(f"  Loaded {path}: {n_added}/{len(data['objectives'])} elites inserted")


# ===================================================================
# Main search loop
# ===================================================================

def run_search() -> None:
    print(f"Device: {DEVICE}")
    print(f"Render workers: {N_WORKERS}\n")

    # 1. PCA ----------------------------------------------------------------
    pca, measure_ranges = get_or_train_pca()
    print(f"Measure ranges: "
          f"{[(f'{lo:.2f}', f'{hi:.2f}') for lo, hi in measure_ranges]}\n")

    # 2. Synth setup --------------------------------------------------------
    print("Setting up Dexed renderer...")
    preset_helper = PresetHelper(SYNTH_NAME, DEXED_EXCLUSIONS)
    postprocessor = ParamPostprocessor(preset_helper)
    n_params = preset_helper.num_used_parameters
    print(f"  Used parameters: {n_params}")

    print(f"  Spawning {N_WORKERS} render workers...")
    pool = create_render_pool(preset_helper)
    print(f"  Worker pool ready.")

    # 3. Audio model on GPU -------------------------------------------------
    print(f"Loading MN04 audio model on {DEVICE}...")
    audio_fe = mn04()
    audio_fe.to(DEVICE)
    audio_fe.eval()

    # 4. pyribs setup -------------------------------------------------------
    print(f"Creating CVTArchive ({N_CVT_CELLS} cells, {N_PCA_DIMS}D)...")
    archive = CVTArchive(
        solution_dim=n_params,
        centroids=N_CVT_CELLS,
        ranges=measure_ranges,
        nearest_neighbors="scipy_kd_tree",
    )

    if RESUME_FROM is not None:
        load_archive(archive, RESUME_FROM)

    rng = np.random.default_rng(42)
    lo = np.zeros(n_params, dtype=np.float64)
    hi = np.ones(n_params, dtype=np.float64)
    emitters = [
        EvolutionStrategyEmitter(
            archive=archive,
            x0=rng.uniform(0.1, 0.9, size=n_params),
            sigma0=SIGMA0,
            ranker="2imp",
            lower_bounds=lo,
            upper_bounds=hi,
            batch_size=BATCH_SIZE,
        )
        for _ in range(N_EMITTERS)
    ]

    scheduler = Scheduler(archive, emitters)

    # 5. Search loop --------------------------------------------------------
    total_per_iter = N_EMITTERS * BATCH_SIZE
    print(f"\nStarting CMA-ME search: {N_ITERATIONS} iters × "
          f"{total_per_iter} solutions/iter\n")

    t0 = time.time()
    explore_rng = np.random.default_rng(123)
    try:
        for itr in range(1, N_ITERATIONS + 1):
            # --- CMA-ME step ---
            solutions = scheduler.ask()
            objectives, measures, n_audible = evaluate_batch(
                solutions, pool, audio_fe, pca, postprocessor,
                preset_helper, DEVICE,
            )
            prev_elites = archive.stats.num_elites
            scheduler.tell(objectives, measures)

            # --- Random exploration injection ---
            if N_RANDOM_PER_ITER > 0:
                rand_solutions = explore_rng.uniform(0.0, 1.0,
                    size=(N_RANDOM_PER_ITER, n_params))
                rand_obj, rand_meas, n_rand_audible = evaluate_batch(
                    rand_solutions, pool, audio_fe, pca, postprocessor,
                    preset_helper, DEVICE,
                )
                archive.add(rand_solutions, rand_obj, rand_meas)
                n_audible += n_rand_audible

            if itr % LOG_EVERY == 0 or itr == 1:
                elapsed = time.time() - t0
                stats = archive.stats
                new_elites = stats.num_elites - prev_elites
                total_eval = total_per_iter + N_RANDOM_PER_ITER
                print(
                    f"  iter {itr:>4d}/{N_ITERATIONS} | "
                    f"elites {stats.num_elites:>6d} | "
                    f"coverage {stats.coverage:>6.2%} | "
                    f"audible {n_audible:>3d}/{total_eval} | "
                    f"new {new_elites:>3d} | "
                    f"time {elapsed:>7.0f}s"
                )

            if itr % CHECKPOINT_EVERY == 0:
                save_results(archive, f"iter{itr}")
    finally:
        pool.terminate()
        pool.join()

    # 6. Final save ---------------------------------------------------------
    save_results(archive, "final")
    elapsed = time.time() - t0
    print(f"\nDone! {archive.stats.num_elites} elites, "
          f"{archive.stats.coverage:.2%} coverage, {elapsed:.0f}s total")


if __name__ == "__main__":
    run_search()
