"""Archive parameter spec (qdexplore.synth.parameter_spec) and its round trip via save_archive."""

from __future__ import annotations

import numpy as np
import pytest
from ribs.archives import GridArchive

from qdexplore.archives.modes import save_archive
from qdexplore.config import DEFAULT_CONFIG, load_config
from qdexplore.synth import PresetHelper, parameter_spec


@pytest.fixture(scope="module")
def helper():
    cfg = load_config(DEFAULT_CONFIG)
    return PresetHelper(cfg["synth_name"], tuple(cfg["dexed_exclusions"]))


def test_spec_partitions_all_parameters(helper):
    s = parameter_spec(helper)
    total = int(s["param_total"])
    assert total == len(helper.parameters) == len(s["param_names"])
    incl, excl = s["param_included_idx"], s["param_excluded_idx"]
    assert len(incl) == helper.num_used_parameters
    assert set(incl).isdisjoint(excl) and set(incl) | set(excl) == set(range(total))
    np.testing.assert_array_equal(s["param_names"][incl], s["param_included_names"])
    np.testing.assert_array_equal(s["param_names"][excl], s["param_excluded_names"])
    assert len(s["param_excluded_values"]) == len(excl)
    assert str(s["param_synth"]) == "dexed"
    assert list(s["param_exclusion_patterns"]) == list(helper.excl_parameters_str)


def test_included_order_is_render_column_order(helper):
    np.testing.assert_array_equal(
        parameter_spec(helper)["param_included_idx"], helper.used_parameters_absolute_idx
    )


def test_save_archive_roundtrip_without_pickle(helper, tmp_path):
    n = helper.num_used_parameters
    store = GridArchive(solution_dim=n, dims=[4], ranges=[(0.0, 1.0)])
    store.add(np.random.default_rng(0).uniform(size=(3, n)), np.zeros(3), np.array([[0.1], [0.5], [0.9]]))
    spec = parameter_spec(helper)
    path = save_archive(store, tmp_path, "t", spec)
    with np.load(path, allow_pickle=False) as z:
        assert z["presets"].shape == (3, n)
        for k, v in spec.items():
            np.testing.assert_array_equal(z[k], v)


def test_save_archive_rejects_clashing_metadata(helper, tmp_path):
    store = GridArchive(solution_dim=2, dims=[2], ranges=[(0.0, 1.0)])
    with pytest.raises(ValueError, match="presets"):
        save_archive(store, tmp_path, "t", {"presets": np.zeros(1)})
