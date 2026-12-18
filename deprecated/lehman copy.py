"""
Novelty Search (Lehman & Stanley, 2011) for generating a large, diverse
population of Dexed synthesizer presets. Uses pyribs ProximityArchive with
EvolutionStrategyEmitter (``ranker="nov"``) so CMA-ES adapts toward novelty
in PCA-projected audio embedding space, plus a CVT result archive for coverage
tracking.

**Objectives:** audible presets get objective ``1.0`` if they pass RMS and (when enabled)
temporal centroid (Peeters et al. 2011 JASA ``g_temporal_centroid_s`` via TemporalMetrics),
strictly below ``TEMPORAL_CENTROID_MAX_SEC`` seconds, and (when enabled) harmonic mean f0
(Peeters toolbox ``harm_f0`` via ``HarmonicMetrics``, mean over finite STFT frames) strictly
below ``HARM_F0_MEAN_MAX_HZ``; silent or filtered rows get ``0.0``
with measures left at zero (no embedding). That weakens them in the CVT archive without dropping
rows from the emitter ``tell`` batch.

Solution space:  ``n_used_params`` latent floats per emitter (see ``CMA_UNBOUNDED``).
Measure space:   PCA-projected audio embeddings  (N_PCA_DIMS floats)

Checkpoints also write eval_batch_*.npz for rows that are **audible** and
**accepted into the proximity archive**: render presets, embeddings, cvt_added.

Start archive (optional): placing a start archive next to this script seeds both
the proximity and result archives via ``START_ARCHIVE_PATH`` — build offline with
``handcrafted_seed.py`` using matching ``pca_model.joblib`` (no sampling dataset
paths needed on server).

Configuration: all hyperparameters are loaded from a YAML file at startup.
Defaults: ``configs/default.yaml`` (MN04 feature extractor).
Override: ``python3 lehman.py --config configs/clap_example.yaml``."""

import argparse
import errno
import multiprocessing
import os
import shutil
import signal
import tempfile
import sys
import time
import warnings
from pathlib import Path

import yaml

import joblib
import numpy as np
import torch
from dotenv import load_dotenv

warnings.filterwarnings("ignore", message=".*stft with return_complex.*")
warnings.filterwarnings("ignore", message=".*torch.cuda.amp.autocast.*")

from ribs.archives import ProximityArchive, CVTArchive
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

from handcrafted_seed import apply_start_archive, load_start_archive_npz  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
N_PCA_DIMS = 12

SYNTH_NAME = "dexed"
DEXED_EXCLUSIONS = (
    "cutoff", "resonance", "output", "master_tune_adj",
    "*_key_sync", "middle_c", "*_switch", "*_break_point",
    "*_scale_depth", "*_key_scale", "*_rate_scaling", "*_key_velocity", 
    "op1_eg_level_4","op2_eg_level_4","op3_eg_level_4",
    "op4_eg_level_4", "op5_eg_level_4", "op6_eg_level_4",
)

SAMPLE_RATE = 32_000
RENDER_DURATION = 5.0
MIDI_NOTE = 60
MIDI_VELOCITY = 100
MIDI_DURATION = 2.0
RMS_THRESHOLD = 0.01

# Optional Peeters et al. (2011) JASA ``g_temporal_centroid_s`` gate (TemporalMetrics TEE path;
# matches ``timbre/extract_peeters2011_features.py``). Requires ``pytimbre``. Implementation:
# ``novelty_search/peeters_temporal_centroid_gate.py`` (+ vendored patch file).
TEMPORAL_CENTROID_GATE = True
TEMPORAL_CENTROID_MAX_SEC = 1.8  # reject if temporal_centroid >= this (seconds)

# Optional Peeters ``harm_f0`` mean gate (HarmonicMetrics f0 mean over finite frames; mirrors
# ``timbre/extract_peeters2011_features.py``). See ``novelty_search/peeters_harmonic_f0_mean_gate.py``.
HARM_F0_MEAN_GATE = True
HARM_F0_MEAN_MAX_HZ = 500.0  # reject if mean harmonic f0 >= this (Hz) or nan / non-finite

# Parallelism (overridden by config n_workers; null → auto)
N_WORKERS = min(os.cpu_count() - 4, 32)

# pyribs Novelty Search hyper-parameters
K_NEIGHBORS = 15
NOVELTY_THRESHOLD = 2
N_EMITTERS = 30
BATCH_SIZE = 36
# EvolutionStrategyEmitter / CMA-ES initial step size.
# If ``CMA_UNBOUNDED`` is False: pyribs uses ``[0,1]`` box bounds and **resamples** until each
# batch row lies in the box — ``sigma0`` too large in ~100-D can stall ``ask()``.
# If True: CMA samples in unbounded R^n (no resample loop); ``ParamPostprocessor`` still clips
# to ``[0,1]`` before Dexed render. Archives may store ``solution`` outside the unit hypercube;
# re-render or analysis should ``np.clip`` to ``[0,1]`` if you need feasible preset vectors.
SIGMA0 = 0.05
# Unbounded CMA (no ``lower_bounds``/``upper_bounds`` in pyribs) vs boxed ``[0,1]`` ask().
CMA_UNBOUNDED = True
N_ITERATIONS = 10000
LOG_EVERY = 1
CHECKPOINT_EVERY = 1000

# If > 0, every N iterations print ``prox_info["novelty"]`` percentiles for this
# batch and the fraction with novelty >= NOVELTY_THRESHOLD (tune the threshold
# to sit between "almost all pass" and "almost none pass"). Set to 0 to disable.
NOVELTY_DIAG_EVERY = 0

# Log audible proximity-archive inserts to eval_batch_*.npz: render preset,
# 192-D MN04, cvt_added (1 if that row entered the CVT archive).
SAVE_EVAL_BATCH_NPZ = True

# Optional result archive for structured coverage tracking
N_RESULT_CVT_CELLS = 15000

# Paths
SCRIPT_DIR = Path(__file__).parent
PCA_MODEL_PATH = SCRIPT_DIR / "pca_model.joblib"
OUTPUT_DIR = SCRIPT_DIR / "results"



SAMPLING_DATA = SCRIPT_DIR.parent / "sampling" / "data" / "datasets" / "eval"
EMBEDDING_PATHS = [
    str(SAMPLING_DATA / "dexed_mn04_eval_v1/audio_embeddings.pkl"),
    #str(SAMPLING_DATA / "dexed_mn04_size=30000_seed=10_test_v1/audio_embeddings.pkl"),
    #str(SAMPLING_DATA / "dexed_mn04_size=30000_seed=600_test_v1/audio_embeddings.pkl"),
]

# Start archive built offline (see ``handcrafted_seed.py``). When this file exists on the server,
# rows are injected into both archives before the first ``ask()``; emitter ``x0`` cycle through
# injected presets (by row index modulo length).
START_ARCHIVE_PATH: Path | None = SCRIPT_DIR / "handcrafted_start_archive_NOEG.npz"  # ``None``: never load

if torch.backends.mps.is_available():
    DEVICE = "mps"
elif torch.cuda.is_available():
    DEVICE = "cuda"
else:
    DEVICE = "cpu"


# ===================================================================
# YAML config loading
# ===================================================================

def _load_config(path: Path) -> dict:
    """Read a YAML config file and return its contents as a dict."""
    with open(path) as f:
        return yaml.safe_load(f)


def _apply_config(cfg: dict) -> None:
    """Write all config values to module globals.

    Called once at startup (before any worker pools or models are created), so
    multiprocessing workers inherit the final values via fork / spawn init.
    """
    global SAMPLE_RATE, RENDER_DURATION, MIDI_NOTE, MIDI_VELOCITY, MIDI_DURATION
    global RMS_THRESHOLD
    global TEMPORAL_CENTROID_GATE, TEMPORAL_CENTROID_MAX_SEC
    global HARM_F0_MEAN_GATE, HARM_F0_MEAN_MAX_HZ
    global N_PCA_DIMS, PCA_MODEL_PATH, EMBEDDING_PATHS
    global SYNTH_NAME, DEXED_EXCLUSIONS
    global K_NEIGHBORS, NOVELTY_THRESHOLD, N_EMITTERS, BATCH_SIZE
    global SIGMA0, CMA_UNBOUNDED, N_ITERATIONS, N_RESULT_CVT_CELLS
    global LOG_EVERY, CHECKPOINT_EVERY, NOVELTY_DIAG_EVERY, SAVE_EVAL_BATCH_NPZ
    global OUTPUT_DIR, START_ARCHIVE_PATH
    global N_WORKERS, DEVICE

    SAMPLE_RATE          = int(cfg["sample_rate"])
    RENDER_DURATION      = float(cfg["render_duration"])
    MIDI_NOTE            = int(cfg["midi_note"])
    MIDI_VELOCITY        = int(cfg["midi_velocity"])
    MIDI_DURATION        = float(cfg["midi_duration"])
    RMS_THRESHOLD        = float(cfg["rms_threshold"])

    TEMPORAL_CENTROID_GATE    = bool(cfg["temporal_centroid_gate"])
    TEMPORAL_CENTROID_MAX_SEC = float(cfg["temporal_centroid_max_sec"])
    HARM_F0_MEAN_GATE         = bool(cfg["harm_f0_mean_gate"])
    HARM_F0_MEAN_MAX_HZ       = float(cfg["harm_f0_mean_max_hz"])

    N_PCA_DIMS       = int(cfg["n_pca_dims"])
    PCA_MODEL_PATH   = SCRIPT_DIR / cfg["pca_model_path"]
    EMBEDDING_PATHS  = [str(p) for p in cfg["embedding_paths"]]

    SYNTH_NAME       = str(cfg["synth_name"])
    DEXED_EXCLUSIONS = tuple(cfg["dexed_exclusions"])

    K_NEIGHBORS       = int(cfg["k_neighbors"])
    NOVELTY_THRESHOLD = float(cfg["novelty_threshold"])
    N_EMITTERS        = int(cfg["n_emitters"])
    BATCH_SIZE        = int(cfg["batch_size"])
    SIGMA0            = float(cfg["sigma0"])
    CMA_UNBOUNDED     = bool(cfg["cma_unbounded"])
    N_ITERATIONS      = int(cfg["n_iterations"])
    N_RESULT_CVT_CELLS = int(cfg["n_result_cvt_cells"])

    LOG_EVERY          = int(cfg["log_every"])
    CHECKPOINT_EVERY   = int(cfg["checkpoint_every"])
    NOVELTY_DIAG_EVERY = int(cfg["novelty_diag_every"])
    SAVE_EVAL_BATCH_NPZ = bool(cfg["save_eval_batch_npz"])

    OUTPUT_DIR = SCRIPT_DIR / cfg["output_dir"]
    sap = cfg.get("start_archive_path")
    START_ARCHIVE_PATH = (SCRIPT_DIR / sap) if sap is not None else None

    n_w = cfg.get("n_workers")
    N_WORKERS = int(n_w) if n_w is not None else min(os.cpu_count() - 4, 32)

    dev = cfg.get("device", "auto")
    if dev == "auto":
        if torch.backends.mps.is_available():
            DEVICE = "mps"
        elif torch.cuda.is_available():
            DEVICE = "cuda"
        else:
            DEVICE = "cpu"
    else:
        DEVICE = str(dev)


# ===================================================================
# Audio feature extractor factory
# ===================================================================

def build_audio_fe(cfg: dict, device: str) -> torch.nn.Module:
    """Instantiate and return the configured audio feature extractor.

    Supported types (``audio_fe.type`` in the config):
      * ``"mn04"`` — EfficientAT MN04 (default, no extra checkpoint needed).
      * ``"clap"`` — LAION CLAP; requires ``audio_fe.clap_checkpoint`` to point
        at the ``*.pt`` checkpoint file.
    """
    fe_cfg = cfg.get("audio_fe", {})
    fe_type = fe_cfg.get("type", "mn04")

    if fe_type == "mn04":
        fe = mn04()
        fe.to(device)
        fe.eval()
        return fe

    if fe_type == "clap":
        from clap_audio_fe import ClapAudioFe

        ckpt = fe_cfg["clap_checkpoint"]
        ckpt_path = Path(ckpt) if Path(ckpt).is_absolute() else SCRIPT_DIR / ckpt
        fe = ClapAudioFe(
            checkpoint=str(ckpt_path),
            clap_sample_rate=int(fe_cfg.get("clap_sample_rate", 48_000)),
            enable_fusion=bool(fe_cfg.get("clap_enable_fusion", False)),
            render_sample_rate=SAMPLE_RATE,
            forward_chunk_size=int(fe_cfg.get("clap_forward_chunk_size", 32)),
        )
        fe.to(device)
        fe.eval()
        return fe

    raise ValueError(f"Unknown audio_fe type: {fe_type!r}. Expected 'mn04' or 'clap'.")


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
    """Compute result archive measure ranges from seed embeddings + padding."""
    projected = pca.transform(embeddings)
    span = projected.max(axis=0) - projected.min(axis=0)
    padding = 0.5 * span
    ranges = list(zip(
        projected.min(axis=0) - padding,
        projected.max(axis=0) + padding,
    ))
    return ranges


def get_or_train_pca() -> tuple[PCA, list[tuple[float, float]]]:
    """Load cached PCA + measure ranges, or train from seed embeddings."""
    if PCA_MODEL_PATH.exists():
        print(f"Loading PCA from {PCA_MODEL_PATH}")
        cached = joblib.load(PCA_MODEL_PATH)
        if isinstance(cached, dict):
            return cached["pca"], cached["ranges"]
        print("  Legacy cache (no ranges), retraining...")

    print("Training PCA on seed embeddings...")
    embeddings = load_embeddings(EMBEDDING_PATHS)
    pca = train_pca(embeddings, N_PCA_DIMS)
    ranges = compute_measure_ranges(pca, embeddings)
    PCA_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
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
        self.discrete_values = []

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
    if TEMPORAL_CENTROID_GATE:
        from pytimbre_temporal_patch import apply_temporal_log_attack_patch

        apply_temporal_log_attack_patch()


def _render_one(args: tuple) -> tuple[float, np.ndarray | None, str]:
    """Render one preset and apply quality gates.

    Returns ``(rms, audio, reason)`` where ``audio`` is ``None`` if any gate
    rejects the sound and ``reason`` is a short diagnostic string:
      - ``"ok"``                        — passed all gates
      - ``"rms=<val>"``                 — below RMS threshold (silent)
      - ``"tc=<val>s"``                 — temporal centroid too late
      - ``"tc=nan"``                    — temporal centroid computation failed
      - ``"f0=<val>Hz"``                — mean harmonic f0 too high
      - ``"f0=nan"``                    — f0 computation failed / no finite frames
    """
    import time

    param_idx, param_values = args
    _worker_renderer.set_parameters(param_idx, param_values)

    t0 = time.perf_counter()
    audio = _worker_renderer.render_note()
    t_render = time.perf_counter() - t0

    rms = float(np.sqrt(np.mean(audio ** 2)))
    if rms < RMS_THRESHOLD:
        return (rms, None, f"rms={rms:.5f}<{RMS_THRESHOLD}  [render={t_render:.2f}s]")

    if TEMPORAL_CENTROID_GATE:
        from peeters_temporal_centroid_gate import temporal_centroid_s_peeters2011

        t1 = time.perf_counter()
        tc = temporal_centroid_s_peeters2011(audio, float(SAMPLE_RATE))
        t_tc = time.perf_counter() - t1
        if not np.isfinite(tc):
            return (rms, None, f"tc=nan  [render={t_render:.2f}s  tc={t_tc:.2f}s]")
        if tc >= TEMPORAL_CENTROID_MAX_SEC:
            return (rms, None, f"tc={tc:.3f}s>={TEMPORAL_CENTROID_MAX_SEC}  [render={t_render:.2f}s  tc={t_tc:.2f}s]")
    else:
        t_tc = 0.0

    if HARM_F0_MEAN_GATE:
        from peeters_harmonic_f0_mean_gate import harmonic_f0_mean_hz_peeters2011

        t2 = time.perf_counter()
        mf0 = harmonic_f0_mean_hz_peeters2011(audio, float(SAMPLE_RATE))
        t_f0 = time.perf_counter() - t2
        if not np.isfinite(mf0):
            return (rms, None, f"f0=nan  [render={t_render:.2f}s  tc={t_tc:.2f}s  f0={t_f0:.2f}s]")
        if mf0 >= HARM_F0_MEAN_MAX_HZ:
            return (rms, None, f"f0={mf0:.1f}Hz>={HARM_F0_MEAN_MAX_HZ}  [render={t_render:.2f}s  tc={t_tc:.2f}s  f0={t_f0:.2f}s]")
    else:
        t_f0 = 0.0

    return (rms, audio, f"ok  [render={t_render:.2f}s  tc={t_tc:.2f}s  f0={t_f0:.2f}s]")


def create_render_pool(preset_helper: PresetHelper) -> multiprocessing.Pool:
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
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray, np.ndarray]:
    """Evaluate a batch of candidate preset vectors.

    Returns (objectives, measures, n_audible, render_presets, mn04_full).
    ``render_presets`` is the postprocessed vector sent to the renderer for each
    row (batch, n_params). ``mn04_full`` is (batch, D_mn04) with NaN rows where
    audio was inaudible, failed RMS, or failed temporal centroid / harmonic mean f0 gates.
    """
    n = len(solutions)
    mn04_dim = int(audio_fe.out_features)
    param_idx = preset_helper.used_parameters_absolute_idx
    # Audible → 1.0, silent → 0.0: CVT cells prefer loud solutions; silent rows
    # keep batch alignment for scheduler/emitter tell (do not omit rows).
    objectives = np.ones(n) # keep as ones to deactivate the objective function
    measures = np.zeros((n, N_PCA_DIMS))

    # --- Phase 1: parallel render ---
    import time as _time
    all_params = postprocessor(solutions)
    work_items = [(param_idx, all_params[i].tolist()) for i in range(n)]
    t_phase1_start = _time.perf_counter()
    results = pool.map(_render_one, work_items)
    t_phase1 = _time.perf_counter() - t_phase1_start

    audio_list: list[np.ndarray] = []
    audio_indices: list[int] = []
    n_rms_fail = n_tc_fail = n_f0_fail = n_ok = 0
    _printed_samples = 0
    for i, (rms, audio, reason) in enumerate(results):
        if audio is None:
            tag = reason.split("=")[0] if "=" in reason else reason
            if tag == "rms":
                n_rms_fail += 1
            elif tag == "tc":
                n_tc_fail += 1
            elif tag == "f0":
                n_f0_fail += 1
            if _printed_samples < 3:
                print(f"  [gate reject #{i}] {reason}", flush=True)
                _printed_samples += 1
            continue
        n_ok += 1
        objectives[i] = 1.0
        audio_list.append(audio)
        audio_indices.append(i)

    print(
        f"  [gates] pass={n_ok}/{n}  "
        f"rms_fail={n_rms_fail}  tc_fail={n_tc_fail}  f0_fail={n_f0_fail}  "
        f"render+gate wall={t_phase1:.1f}s",
        flush=True,
    )
    
    render_presets = np.asarray(all_params, dtype=np.float32)
    mn04_full = np.full((n, mn04_dim), np.nan, dtype=np.float32)

    if not audio_list:
        return objectives, measures, 0, render_presets, mn04_full

    # --- Phase 2: batch audio embedding on GPU ---
    audio_batch = torch.from_numpy(np.stack(audio_list, axis=0)).float().to(device)
    with torch.no_grad():
        embeddings = audio_fe(audio_batch).cpu().numpy()

    # --- Phase 3: batch PCA projection ---
    projected = pca.transform(embeddings)
    for j, sol_idx in enumerate(audio_indices):
        measures[sol_idx] = projected[j]
        mn04_full[sol_idx] = embeddings[j].astype(np.float32, copy=False)

    return objectives, measures, len(audio_list), render_presets, mn04_full


# ===================================================================
# Result saving
# ===================================================================

def _write_npz_resilient(
    path: Path,
    *,
    compressed: bool,
    **arrays: np.ndarray,
) -> Path:
    """Write ``.npz`` via a temp file + replace. If replacing an existing file
    fails with permission denied (e.g. root-owned artifact from Docker), write a
    timestamped sibling file instead.

    The temp file is created next to the destination when that directory is
    writable; otherwise under :func:`tempfile.gettempdir` (e.g. ``/tmp``) so a
    read-only or root-owned ``results/`` mount does not block the atomic write.

    Writes through an **open binary file object** passed to ``savez`` — passing
    only a path string can fail on some NumPy / Docker / volume setups (no file
    created, then :func:`os.replace` raises ``FileNotFoundError``).

    If the temp file lives on another filesystem (e.g. ``/tmp`` vs Docker bind
    mount), :func:`os.replace` raises ``EXDEV``; we then :func:`shutil.copyfile`
    and remove the temp (not atomic across FS, but completes the save).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    saver = np.savez_compressed if compressed else np.savez
    candidates = [path]
    if path.exists():
        candidates.append(
            path.with_name(
                f"{path.stem}_{time.strftime('%Y%m%d_%H%M%S')}{path.suffix}"
            )
        )
    last_err: OSError | None = None
    dest_dir = os.fspath(path.parent)
    tmp_dir_fallback = tempfile.gettempdir()
    for dest in candidates:
        dest_str = os.fspath(dest)
        tmp = None
        tmp_name: str | None = None
        for tmp_dir in (dest_dir, tmp_dir_fallback):
            try:
                tmp = tempfile.NamedTemporaryFile(
                    mode="wb",
                    suffix=".npz",
                    prefix=f".{dest.stem}_",
                    dir=tmp_dir,
                    delete=False,
                )
                tmp_name = tmp.name
                break
            except OSError as e:
                if tmp_dir == tmp_dir_fallback:
                    raise
                if e.errno not in (errno.EACCES, errno.EPERM, errno.EROFS):
                    raise
        assert tmp is not None and tmp_name is not None
        try:
            saver(tmp, **arrays)
            tmp.flush()
            os.fsync(tmp.fileno())
        except Exception:
            tmp.close()
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        tmp.close()
        try:
            if not os.path.isfile(tmp_name) or os.path.getsize(tmp_name) == 0:
                raise OSError(
                    errno.EINVAL,
                    f"savez produced empty or missing file {tmp_name!r}",
                )
            try:
                os.replace(tmp_name, dest_str)
            except OSError as rep_e:
                if rep_e.errno != errno.EXDEV:
                    raise
                shutil.copyfile(tmp_name, dest_str)
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
        except OSError as e:
            last_err = e
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            if dest is candidates[-1]:
                raise
            if e.errno not in (errno.EACCES, errno.EPERM):
                raise
            continue
        if dest != path:
            print(
                f"  Note: could not overwrite {path.name} (permission); "
                f"wrote {dest.name} instead."
            )
        return dest
    assert last_err is not None
    raise last_err


def _npz_field(arr) -> np.ndarray:
    """Dense writable ndarray for ``savez`` (pyribs/pandas may be read-only)."""
    a = np.asarray(arr, order="C")
    if not a.flags.writeable:
        a = a.copy()
    return a


def save_archive(archive, tag: str, label: str = "") -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = archive.data(return_type="pandas")
    path = OUTPUT_DIR / f"archive_{tag}.npz"
    written = _write_npz_resilient(
        path,
        compressed=False,
        presets=_npz_field(df.get_field("solution")),
        objectives=_npz_field(df.get_field("objective")),
        measures=_npz_field(df.get_field("measures")),
    )
    print(f"  Saved {len(df)} presets → {written} {label}")


def save_run_checkpoints(
    archive: ProximityArchive,
    result_archive: CVTArchive,
    eval_preset_buf: list[np.ndarray],
    eval_mn04_buf: list[np.ndarray],
    eval_cvt_buf: list[np.ndarray],
    *,
    ns_tag: str = "ns_final",
    cvt_tag: str = "cvt_final",
    eval_tag: str = "final",
) -> None:
    """Write archives and eval log. Runs before pool teardown on exit / Ctrl+C.

    SIGINT is ignored during I/O so a second ^C does not abort mid-write.
    """
    prev_sigint = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        print("  Writing proximity archive...", flush=True)
        save_archive(archive, ns_tag, "(proximity)")
        print("  Writing CVT archive...", flush=True)
        save_archive(result_archive, cvt_tag, "(result)")
        if SAVE_EVAL_BATCH_NPZ:
            print("  Writing eval_batch log (can be slow if buffer is large)...", flush=True)
            flush_eval_batch_buffer(
                eval_preset_buf, eval_mn04_buf, eval_cvt_buf, eval_tag
            )
    finally:
        signal.signal(signal.SIGINT, prev_sigint)


def flush_eval_batch_buffer(
    buf_presets: list[np.ndarray],
    buf_mn04: list[np.ndarray],
    buf_cvt_added: list[np.ndarray],
    tag: str,
) -> None:
    """Concatenate per-iteration batch logs, write compressed npz, clear lists."""
    if not buf_presets:
        return
    presets = np.concatenate(buf_presets, axis=0)
    mn04 = np.concatenate(buf_mn04, axis=0)
    cvt_added = np.concatenate(buf_cvt_added, axis=0)
    buf_presets.clear()
    buf_mn04.clear()
    buf_cvt_added.clear()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"eval_batch_{tag}.npz"
    written = _write_npz_resilient(
        path,
        compressed=True,
        presets=presets,
        mn04=mn04,
        cvt_added=cvt_added,
    )
    print(
        f"  Saved {len(presets)} audible proximity rows (presets {presets.shape}, "
        f"mn04 {mn04.shape}, cvt_added {cvt_added.shape}) → {written}"
    )

def _tell_proximity_and_cvt(
    scheduler: Scheduler,
    proximity_archive: ProximityArchive,
    result_archive: CVTArchive,
    objectives: np.ndarray,
    measures: np.ndarray,
) -> tuple[dict, dict]:
    """Same effect as ``Scheduler.tell`` + ``result_archive.add``, but returns both ``add_info`` dicts.

    Uses the scheduler's internal solution buffer and per-emitter batch sizes from
    the last ``ask()``. Must stay aligned with :class:`ribs.schedulers.Scheduler`.
    """
    if scheduler._last_called != "ask":
        raise RuntimeError("ask() must be called before tell (scheduler state).")
    solutions = scheduler._cur_solutions
    objectives = np.asarray(objectives)
    measures = np.asarray(measures)
    prox_info = proximity_archive.add(
        solution=solutions,
        objective=objectives,
        measures=measures,
    )
    cvt_info = result_archive.add(
        solution=solutions,
        objective=objectives,
        measures=measures,
    )
    pos = 0
    for emitter, n in zip(scheduler.emitters, scheduler._num_emitted, strict=True):
        end = pos + n
        emitter.tell(
            solution=solutions[pos:end],
            objective=objectives[pos:end],
            measures=measures[pos:end],
            add_info={k: v[pos:end] for k, v in prox_info.items()},
        )
        pos = end
    scheduler._last_called = "tell"
    return prox_info, cvt_info


# ===================================================================
# Main search loop
# ===================================================================

def run_search(cfg: dict | None = None) -> None:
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

    # 3. Audio feature extractor on GPU -------------------------------------
    fe_type = (cfg or {}).get("audio_fe", {}).get("type", "mn04")
    print(f"Loading {fe_type.upper()} audio model on {DEVICE}...")
    audio_fe = build_audio_fe(cfg or {}, DEVICE)

    # 4. pyribs Novelty Search setup ----------------------------------------
    print(f"Creating ProximityArchive (k={K_NEIGHBORS}, "
          f"threshold={NOVELTY_THRESHOLD}, {N_PCA_DIMS}D)...")
    archive = ProximityArchive(
        solution_dim=n_params,
        measure_dim=N_PCA_DIMS,
        k_neighbors=K_NEIGHBORS,
        novelty_threshold=NOVELTY_THRESHOLD,
        seed=42,
    )

    result_archive = CVTArchive(
        solution_dim=n_params,
        centroids=N_RESULT_CVT_CELLS,
        ranges=measure_ranges,
        nearest_neighbors="scipy_kd_tree",
    )

    seed_presets_for_x0: np.ndarray | None = None
    if START_ARCHIVE_PATH is not None:
        sap = START_ARCHIVE_PATH
        if sap.is_file():
            print(f"Loading start archive: {sap}", flush=True)
            sp_presets, sp_obj, sp_meas = load_start_archive_npz(sap)
            if sp_presets.shape[1] != n_params:
                raise ValueError(
                    f"Start archive presets dim {sp_presets.shape[1]} != synth used params "
                    f"{n_params}"
                )
            if sp_meas.shape[1] != N_PCA_DIMS:
                raise ValueError(
                    f"Start archive measures dim {sp_meas.shape[1]} != N_PCA_DIMS "
                    f"{N_PCA_DIMS}"
                )
            apply_start_archive(
                archive, result_archive, sp_presets, sp_obj, sp_meas
            )
            seed_presets_for_x0 = sp_presets
        else:
            print(f"No start archive at {sap} — cold start.")

    rng = np.random.default_rng(42)
    es_bounds = {}
    if not CMA_UNBOUNDED:
        es_bounds["lower_bounds"] = np.zeros(n_params, dtype=np.float64)
        es_bounds["upper_bounds"] = np.ones(n_params, dtype=np.float64)
    if CMA_UNBOUNDED:
        print("  CMA-ES: unbounded (no box resampling); ParamPostprocessor clips for Dexed.")
    else:
        print("  CMA-ES: bounded to [0,1] (pyribs resamples out-of-box proposals).")

    emitters = [
        EvolutionStrategyEmitter(
            archive=archive,
            x0=np.asarray(
                seed_presets_for_x0[i % seed_presets_for_x0.shape[0]],
                dtype=np.float64,
                order="C",
            ).copy()
            if seed_presets_for_x0 is not None
            else rng.uniform(0.1, 0.9, size=n_params),
            sigma0=SIGMA0,
            ranker="nov",
            selection_rule="mu",
            restart_rule="basic",
            batch_size=BATCH_SIZE,
            seed=42 + i,
            **es_bounds,
        )
        for i in range(N_EMITTERS)
    ]

    scheduler = Scheduler(archive, emitters, result_archive=None)

    # 5. Search loop --------------------------------------------------------
    total_per_iter = N_EMITTERS * BATCH_SIZE
    print(f"\nStarting Novelty Search: {N_ITERATIONS} iters × "
          f"{total_per_iter} solutions/iter\n")

    t0 = time.time()
    eval_preset_buf: list[np.ndarray] = []
    eval_mn04_buf: list[np.ndarray] = []
    eval_cvt_buf: list[np.ndarray] = []
    try:
        for itr in range(1, N_ITERATIONS + 1):
            solutions = scheduler.ask()
            objectives, measures, n_audible, render_presets, mn04_batch = (
                evaluate_batch(
                    solutions, pool, audio_fe, pca, postprocessor,
                    preset_helper, DEVICE,
                )
            )
            prev_ns_elites = archive.stats.num_elites
            prox_info, cvt_info = _tell_proximity_and_cvt(
                scheduler, archive, result_archive, objectives, measures,
            )
            prox_mask = prox_info["status"] > 0
            audible_mask = objectives > 0
            keep_mask = prox_mask & audible_mask
            cvt_added = (cvt_info["status"] > 0).astype(np.uint8)

            if SAVE_EVAL_BATCH_NPZ and np.any(keep_mask):
                eval_preset_buf.append(render_presets[keep_mask])
                eval_mn04_buf.append(mn04_batch[keep_mask])
                eval_cvt_buf.append(cvt_added[keep_mask])

            if itr % LOG_EVERY == 0 or itr == 1:
                elapsed = time.time() - t0
                ns_stats = archive.stats
                res_stats = result_archive.stats
                new_novel = ns_stats.num_elites - prev_ns_elites
                print(
                    f"  iter {itr:>5d}/{N_ITERATIONS} | "
                    f"novel {ns_stats.num_elites:>6d} | "
                    f"cvt {res_stats.num_elites:>6d} ({res_stats.coverage:>5.2%}) | "
                    f"audible {n_audible:>3d}/{total_per_iter} | "
                    f"new {new_novel:>3d} | "
                    f"time {elapsed:>7.0f}s"
                )


            if itr % CHECKPOINT_EVERY == 0:
                save_archive(archive, f"ns_iter{itr}", "(proximity)")
                save_archive(result_archive, f"cvt_iter{itr}", "(result)")
                # Do not flush eval_batch on the last iteration here: the buffer
                # would be cleared and ``finally`` would see an empty buffer, so
                # no eval_batch_final.npz. Skip eval flush when itr == N_ITERATIONS
                # and let save_run_checkpoints write eval_batch_final.
                if SAVE_EVAL_BATCH_NPZ and itr < N_ITERATIONS:
                    flush_eval_batch_buffer(
                        eval_preset_buf,
                        eval_mn04_buf,
                        eval_cvt_buf,
                        f"iter{itr}",
                    )
    except KeyboardInterrupt:
        print("\nKeyboardInterrupt — will save, then shut down workers...")
    finally:
        # Persist *before* pool.terminate(): terminate() blocks on the pool's
        # result thread until workers finish; stuck DawDreamer renders can hang
        # forever, so archives must be written first.
        save_run_checkpoints(
            archive,
            result_archive,
            eval_preset_buf,
            eval_mn04_buf,
            eval_cvt_buf,
        )
        print("  Stopping render pool (may block until busy workers exit)...", flush=True)
        pool.terminate()
        pool.join()

    elapsed = time.time() - t0
    print(f"\nDone! {archive.stats.num_elites} novel elites, "
          f"{result_archive.stats.num_elites} CVT elites "
          f"({result_archive.stats.coverage:.2%} coverage), "
          f"{elapsed:.0f}s total")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Novelty Search for Dexed synthesizer presets."
    )
    ap.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).parent / "configs" / "clap_example.yaml",
        help="Path to YAML config file (default: configs/default.yaml).",
    )
    args = ap.parse_args()
    cfg = _load_config(args.config)
    _apply_config(cfg)
    run_search(cfg)
