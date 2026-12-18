"""QD exploration of a synth's sound space (Dexed -> CLAP -> PCA measures, pyribs).

Layout:
    engine.py       config-driven run loop (entry point: ``qd_explore.py``)
    config.py       YAML loading (``extends:``), project-root paths
    synth.py        vendored Dexed access (``lib/``), renderer helpers
    params.py       parameter post-processing / layout / sampling
    archives/       archive factory per mode, CVT + proximity archives
    emitters/       CMA / catCMA / random / uniform emitters
    evaluation/     render engine, CLAP features, PCA, pitch, quality
    runio.py        atomic saves, logging, graceful shutdown

Keep this file import-free: ``engine`` sets CUDA env vars before torch loads.
"""
