#!/usr/bin/env python3
"""Generate uniformly random Dexed presets as an ``.npz`` for ``render_eval_batch_wav.py``.

Only the *used* (non-excluded) parameters are randomized; excluded parameters are
not stored and stay at their defaults, because the renderer pins them to
``PresetHelper.excl_parameters_val`` (the ``default_value`` of each parameter in
``lib/src/data/synths/dexed.py``). Exclusions come from ``--config``
(``dexed_exclusions``), so use the same config here and when rendering.

Sampling, per used parameter:
  * continuous (``num``, no cardinality): uniform over the full [0, 1] range. The
    per-parameter ``interval`` in ``dexed.py`` (e.g. ``lfo_delay`` (0, 0.5),
    ``op*_eg_rate_4`` (0.45, 1)) is deliberately ignored, and no clipping is applied.
  * discrete (``cat`` / ``bin`` / ``num`` with cardinality): uniform over its valid
    ``cat_values`` (excluded categories such as LFO S&H are never drawn)

The output has the same layout as a search archive: ``presets`` with shape
``(n, num_used_parameters)``, where column ``j`` is internal parameter
``param_included_idx[j]``, plus the ``param_*`` arrays from ``parameter_spec``.

    python3 scripts/random_presets.py --n 10000 --seed 0
    python3 scripts/render_eval_batch_wav.py results/random_presets/random_presets_n10000_seed0.npz \\
        --subset 10000 --tail-exponent 0
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from qdexplore.config import DEFAULT_CONFIG, PROJECT_ROOT, load_config
from qdexplore.params import ParamSpace
from qdexplore.runio import atomic_save_npz
from qdexplore.synth import PresetHelper, parameter_spec


def sample_random_presets(space: ParamSpace, n: int, rng: np.random.Generator) -> np.ndarray:
    """``(n, n_params)`` presets: continuous uniform on [0, 1], discrete uniform over ``cat_values``."""
    x = np.empty((n, space.n_params), dtype=np.float64)
    if space.n_continuous:
        x[:, space.continuous_idx] = rng.uniform(0.0, 1.0, size=(n, space.n_continuous))
    for j, idx in enumerate(space.discrete_idx):
        x[:, idx] = rng.choice(space.cat_values[j], size=n)
    return x


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=10000, help="Number of presets (default 10000)")
    ap.add_argument("--seed", type=int, default=42, help="RNG seed (default 42)")
    ap.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Config for synth_name + dexed_exclusions (default configs/base.yaml)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output .npz (default results/random_presets/random_presets_n<N>_seed<S>.npz)",
    )
    args = ap.parse_args()
    if args.n <= 0:
        raise SystemExit("--n must be positive")

    cfg = load_config(args.config)
    preset_helper = PresetHelper(
        synth_name=str(cfg["synth_name"]),
        parameters_to_exclude=tuple(cfg["dexed_exclusions"]),
    )
    space = ParamSpace.from_preset_helper(preset_helper)

    rng = np.random.default_rng(args.seed)
    # No ParamPostprocessor here: it would clip continuous params back to their intervals.
    presets = sample_random_presets(space, args.n, rng)

    out = args.out or (
        PROJECT_ROOT / "results" / "random_presets" / f"random_presets_n{args.n}_seed{args.seed}.npz"
    )
    atomic_save_npz(
        out,
        presets=presets,
        seed=np.array(args.seed, dtype=np.int64),
        config=np.array(str(args.config)),
        **parameter_spec(preset_helper),
    )

    print(f"Used params: {space.n_params} (continuous={space.n_continuous}, "
          f"categorical={space.n_categorical}); "
          f"excluded at default: {len(preset_helper.excl_parameters_idx)}")
    print(f"Wrote {args.n} presets to {out}")


if __name__ == "__main__":
    main()
