# CLAUDE.md

Diversity Optimisation (DO) search over the **Dexed** FM synth's parameter space. Each
candidate preset is rendered (DawDreamer + Dexed VST3), embedded with CLAP, and
projected by a PCA into a low-dimensional **measure space**. pyribs archives and
emitters then explore that space for diverse (and optionally qualitative, in some audio feature) presets.

Python package: `qdexplore` (Python >= 3.11). Older docs and scripts call the repo
root `novelty_search/`; that is this directory.


## Running

Real runs happen in Docker on a multi-GPU server; [ops/RUNBOOK.md](ops/RUNBOOK.md)
is the source of truth for the build, the bind mounts and the batch scripts.

```bash
docker build --rm -t eriknord_novelty .
python3 qd_explore.py --config configs/experiments/ns/ns_cma_nov.yaml   # or: python3 -m qdexplore --config ...
./ops/run_all_ns_dds.sh       # diversity-only batch;  ./ops/run_all_quality.sh for quality modes
```

- `configs/`, `data/` and `results/` are `.dockerignore`d and bind-mounted at run
  time. Editing a config never needs a rebuild. Code, `requirements.txt`,
  `pyproject.toml` or `checkpoints/` changes do.
- Run containers with `--user "$(id -u):$(id -g)"` so the files in `results/` are not
  owned by root.
- Local (non-Docker) runs need `DEXED_PATH` in `.env` (see `.env.example`), the
  `requirements.txt` stack plus `laion-clap --no-deps`, and `pip install -e .`.
  The local macOS python has none of these installed.

## Tests

```bash
pytest            # testpaths=tests, pythonpath=. (pyproject.toml)
pytest tests/test_qd_modes.py -q
```

Tests that need heavy dependencies skip themselves via `pytest.importorskip`:
`dawdreamer`, `laion_clap`, `open_clip`, and the CLAP checkpoint at
`checkpoints/630k-audioset-best.pt`. Realistically the suite runs inside the
Docker image or a full dev env.

## Architecture

The entry point is [qd_explore.py](qd_explore.py), which calls `qdexplore.engine.main`.
One run is one `(mode, operator, ranker)` combination, built in
[qdexplore/engine.py](qdexplore/engine.py) `run()`:

1. **PCA** ([evaluation/pca.py](qdexplore/evaluation/pca.py)): `get_or_train_pca`
   loads `pca_model_path`, or trains it from `embedding_paths` (torch `.pkl`
   `(N, D)` tensors) and caches `{pca, ranges}` as joblib. The ranges become the
   archive bounds. `measure_space: clap` skips this step: the measures are then the full
   embedding, with bounds [-1, 1].
2. **Synth** ([synth.py](qdexplore/synth.py)): importing it puts `lib/` on
   `sys.path`. `PresetHelper` applies `dexed_exclusions` (glob patterns).
   `ParamSpace` ([params.py](qdexplore/params.py)) holds the continuous / categorical
   layout. After `scheduler.ask()` the engine clips solutions to [0, 1] (Dexed does not
   clamp, and can return NaN audio) and `remove_excluded_categories` keeps LFO sample &
   hold out. Both are in-place, so the archived `presets` are what was rendered. The
   narrower `interval`s in `dexed.py` are not used by the search.
3. **Audio FE** ([evaluation/features.py](qdexplore/evaluation/features.py)):
   `audio_fe.type: clap` (LAION-CLAP, 512-d, with a fast forward path that bypasses
   the `laion_clap` per-row loops) or `clap2` (open_clip, 640-d for the medium
   model). At start-up the engine checks that the PCA input dim matches the
   extractor. With `audio_fe.devices` resolving to more than one GPU (default
   `auto`), `build_audio_fe` returns a `MultiDeviceFe`
   ([evaluation/multi_device.py](qdexplore/evaluation/multi_device.py)): one
   replica per GPU, row shards run in threads, chunk halved on CUDA OOM.
   `clap_forward_chunk_size` is per GPU.
4. **Archives** ([archives/modes.py](qdexplore/archives/modes.py)): `make_archives`
   returns a `ModeArchives`. `archives.archive` ranks, `archives.store` holds the
   elites that get saved.
   - `ns`: `BoundedProximityArchive` (novelty, zero objective). Its k-NN is an exact
     brute-force search on the GPU ([archives/knn.py](qdexplore/archives/knn.py),
     `knn_devices`) instead of the pyribs KD-tree, so its `add` is a reimplementation
     of `ProximityArchive.add`. `tests/test_proximity_knn.py` compares it with stock
     pyribs; run it after a pyribs upgrade.
   - `nslc`: proximity archive with local competition, quality objective
   - `ns-cvt`: elitist CVT, zero objective
   - `cma-mae`: annealed CVT plus an elitist result CVT, quality objective
   - `dds`: KDE `DensityArchive`, with a proximity store so its output has the
     same npz format as `ns`
   - Allowed and default rankers per mode are in `ALLOWED_RANKERS` /
     `DEFAULT_RANKERS`.
5. **Render engine** ([evaluation/render.py](qdexplore/evaluation/render.py)):
   a multiprocessing pool of Dexed renderers (one `PresetRenderer` per worker; LUFS
   is computed in the workers), then a batched GPU embedding, then PCA measures.
   There are **no hard gates**: silent renders are still embedded and only get low
   soft quality.
6. **Quality** (`nslc`, `cma-mae` only;
   [evaluation/quality.py](qdexplore/evaluation/quality.py),
   [pitch.py](qdexplore/evaluation/pitch.py)): pitch objective (Gaussian comb
   around C4 on the torchcrepe median F0) × loudness plateau (LUFS). The pitch
   pool (`crepe_devices: all`, one spawned worker per GPU) runs concurrently with
   the CLAP forward on the same cards. The `base.yaml` chunk and batch sizes are
   tuned for 8x GTX 1080 Ti (11 GB): CLAP and crepe must fit on one card together.
7. **Emitters** ([emitters/operators.py](qdexplore/emitters/operators.py)):
   - `cma` and `catcma` both use pyribs `EvolutionStrategyEmitter`. `catcma` plugs
     in `CatCMAEvolutionStrategy` from [emitters/catcma.py](qdexplore/emitters/catcma.py),
     which has native categoricals.
   - `random` and `uniform` are baselines whose `tell` does nothing.
8. **Loop**: `scheduler.ask()`, then `render_engine.evaluate`, then the objective,
   then `tell_with_info`. `tell_with_info` is a copy of `Scheduler.tell` that also
   returns `add_info` for logging, and it reaches into private `Scheduler._*`
   attributes. It is fragile across pyribs upgrades.

### Outputs (`results/<run_name>/`)
- `archive_<mode>_final.npz` (and `archive_<mode>_iter<N>.npz` checkpoints): the
  elite arrays (presets, objectives, measures, clap, audible, ...) plus the
  `param_*` layout metadata from `synth.parameter_spec`. All fields load without
  `allow_pickle`.
  - Column `j` of `presets` is internal parameter `param_included_idx[j]`.
  - These indices are internal ones (from `lib/src/data/synths/dexed.py`), not
    plugin indices.
  - `measure_space` is `pca` or `clap`. With `clap`, `measures` is the embedding and
    there is no separate `clap` array.
- Per-iteration metrics from `IterationLogger` (`metrics*` files).
- Writes are atomic (`runio.atomic_save_npz`). SIGINT/SIGTERM (`GracefulKiller`)
  finishes the current iteration and saves once.
- `ops/` scripts treat a run as done when `archive_*_final.npz` exists.

## Configs

- [configs/base.yaml](configs/base.yaml) documents every key.
- Experiments live in `configs/experiments/<group>/*.yaml`. Each sets
  `extends: ../../base.yaml`, a `run_name`, `mode`, `operator` and `ranker`.
- `load_config` deep-merges nested dicts and overrides everything else.
- Relative paths resolve against the repo root (`config.resolve_path` /
  `PROJECT_ROOT`).
- `run_name` must be a top-level key: `ops/_common.sh` greps for it with sed.
- New experiment: copy a sibling YAML, give it a unique `run_name`, and add it to
  the relevant `ops/run_*.sh` list if it should run in batches.

## Offline scripts (`scripts/`)

| Script | Purpose |
|---|---|
| `embed_wavs.py` | Corpus WAVs to an embeddings `.pkl` with the configured extractor (multi-GPU via `audio_fe.devices`; `--workers` load WAVs ahead of the GPUs) |
| `build_pca.py` | Train or cache a PCA (`--n-dims`, `--out`, `--force`) |
| `handcrafted_seed.py` | Build a warm-start archive `.npz` for `start_archive_path` |
| `render_eval_batch_wav.py` | Render WAVs and `manifest.json` from archive / eval npz or HCP preset JSON, exactly as the search does |

Scripts take `--config` so that they share the synth, exclusion and audio settings
with the search.

## Vendored code (`lib/`)

Third-party code adapted from synth-proxy (Combes et al.), with only Dexed kept. It
imports as top-level `utils.*` / `src.*`, so import `qdexplore.synth` before it
(the scripts rely on that ordering). See [lib/README.md](lib/README.md).

`PresetRenderer` maps internal parameter indices to plugin indices **by name**
(`build_param_index_map`; Dexed has an extra `MonoMode` slot, and `middle_c`
corresponds to `TRANSPOSE`). It raises an error when they don't match.

## Gotchas

- **Changing the extractor or how renders are produced invalidates the PCA.**
  Measures from an old PCA and a new extractor or render setup are meaningless.
  Rebuild the embeddings and the PCA, and use new `pca_model_path` / `run_name`.
  `test_clap_audio_fe.py` guards the CLAP fast path for this reason.
- `base.yaml` points at `data/pca/pca_model_clap.joblib` and
  `data/embeddings/...pkl`. Neither is in git (only `pca_model_clap{12,32}dim.joblib`
  are committed). If the PCA file is missing, the run trains one from the
  embeddings, which must exist.
- Changing `dexed_exclusions` changes the solution dimension and the column layout.
  Old archives and start archives then no longer line up; check their `param_*`
  metadata.
- Large or generated data is gitignored: `results/`, `data/embeddings/`,
  `data/centroids/` (CVT centroid cache keyed by cells, dims and seed),
  `checkpoints/*.pt`, and the HF/torch/numba caches.
- Dependency pins in `requirements.txt` are deliberate. The comments explain them:
  numpy `<2.3` because of numba, webdataset `0.2.x`, ribs `>=0.11`. `laion-clap`
  is installed with `--no-deps`.
- Never commit to git. Leave that to me, Erik.

- This warning is harmless !!: error: attempt to map invalid URI '/opt/vst3/Dexed.vst3'