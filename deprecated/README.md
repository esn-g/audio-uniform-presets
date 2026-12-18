# Deprecated scripts

Archived engines and helpers superseded by `qd_explore.py` (kept for reference,
excluded from the Docker image via `.dockerignore`):

- `lehman.py` / `lehman copy.py` — previous CMA-ME engine (own render loop,
  gates, CVT result archive). `handcrafted_seed.py --verify-sample` still loads
  it from here for an optional postprocessor diagnostic.
- `novelty_search.py` / `novelty_search_base.py` — original novelty-search
  scripts.
- `peeters_harmonic_f0_mean_gate.py` — hard pitch gate; only used by lehman.
  (`qd_explore` uses the pitch*loudness quality from `quality.py` instead.)
- `configs/default.yaml`, `configs/clap_example.yaml` — lehman-era configs.
  `qd_explore` runs use `configs/base.yaml` + `configs/experiments/*.yaml`.
