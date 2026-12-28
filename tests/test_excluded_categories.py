"""LFO sample & hold can never be rendered or archived (``remove_excluded_categories``)."""

from __future__ import annotations

import numpy as np
from ribs.archives import ProximityArchive
from ribs.emitters import EvolutionStrategyEmitter
from ribs.schedulers import Scheduler

from qdexplore.config import DEFAULT_CONFIG, load_config
from qdexplore.params import ParamSpace, remove_excluded_categories
from qdexplore.synth import PresetHelper


def _dexed():
    cfg = load_config(DEFAULT_CONFIG)
    helper = PresetHelper(cfg["synth_name"], tuple(cfg["dexed_exclusions"]))
    return ParamSpace.from_preset_helper(helper), helper.relative_idx_from_name("lfo_wave")


def test_only_lfo_wave_is_changed():
    space, wave = _dexed()
    x = np.random.default_rng(0).uniform(-0.5, 1.5, size=(500, space.n_params))
    raw = x.copy()
    remove_excluded_categories(x, space)
    # Dexed selects round(value * 5); 5 is S&H.
    assert set(np.rint(x[:, wave] * 5)) == {0, 1, 2, 3, 4}
    others = np.arange(space.n_params) != wave
    np.testing.assert_array_equal(x[:, others], raw[:, others])


def test_archive_stores_the_rendered_values():
    space, wave = _dexed()
    archive = ProximityArchive(
        solution_dim=space.n_params, measure_dim=2, k_neighbors=3, novelty_threshold=0.0,
    )
    emitter = EvolutionStrategyEmitter(
        archive, x0=np.ones(space.n_params), sigma0=0.2, ranker="nov", batch_size=16, seed=0,
    )
    scheduler = Scheduler(archive, [emitter])
    rng = np.random.default_rng(0)
    for _ in range(3):
        solutions = scheduler.ask()  # same steps as the engine loop
        assert solutions.max() > 1.0
        np.clip(solutions, 0.0, 1.0, out=solutions)
        remove_excluded_categories(solutions, space)
        scheduler.tell(np.zeros(len(solutions)), rng.normal(size=(len(solutions), 2)))
    assert len(archive) > 0
    stored = archive.data("solution")
    assert stored.min() >= 0.0 and stored.max() <= 1.0
    assert stored[:, wave].max() <= 0.8
