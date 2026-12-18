# Vendored synth code

Third-party code copied into this repo (not installed from pip). `qdexplore/synth.py`
puts `lib/` on `sys.path`, so these import as top-level `utils.*` / `src.*`.

| Path | Used for |
|---|---|
| `utils/synth/preset_helper.py` | `PresetHelper`: parameter layout, exclusions, used/excluded indices |
| `utils/synth/preset_renderer.py` | `PresetRenderer`: DawDreamer wrapper that renders one note |
| `utils/synth/synth_parameter.py` | `SynthParameter` definition |
| `utils/synth/hcp_processor.py` | `ProcessHCPresets`: converts handcrafted preset JSON to the search space (`scripts/handcrafted_seed.py`, `scripts/render_eval_batch_wav.py`) |
| `src/data/synths/dexed.py` | Dexed parameter table (`SYNTH_PARAMETERS`) |

Origin: adapted from the synth-proxy project (P. Combes et al., "Neural proxies
for sound synthesizers"). 

Local changes vs. upstream: only Dexed is kept (Diva/TAL-NoiseMaker tables and the
EfficientAT/MN04 audio models were removed; see git history before the Phase 2
restructure commit).

`utils/synth/preset_renderer.py` maps internal parameter indices to the plugin's
by **name** at start-up (`build_param_index_map`) instead of the old hard-coded
"+1 after index 3" offset (Dexed's DawDreamer list has an extra `MonoMode` slot),
which was only enabled when the plugin file was named "dexed". `middle_c` is
matched to the plugin's `TRANSPOSE`. A mismatch with the loaded plugin raises.
