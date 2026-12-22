#!/usr/bin/env python3
"""Generate augmented versions of real Dexed presets as an ``.npz`` for ``render_eval_batch_wav.py``.

The counterpart of ``random_presets.py``: instead of sampling uniformly, each row starts from a
real DX7 preset in ``data/dexed_presets.sqlite`` (the spinvae2 database) and gets a random set of
edits. The recipe is AutoSynth's (Helm) ``augment_preset``, adapted to the DX7:

  * one strength tier per preset sets the step size: local / medium / strong / extreme
    (``--tier-weights``; extreme is off by default and ends up close to a new sound)
  * the number of edits is geometric (mean 10; extreme adds 15)
  * parameters that cannot be heard in this preset are rarely picked, e.g. LFO speed when the
    LFO is not routed anywhere, or an envelope rate between two equal levels
  * continuous parameters take a reflected Gaussian step, ordered ones move by whole steps,
    nominal ones are redrawn; the LFO routes (vibrato, tremolo per operator) are added,
    removed, moved or rescaled as a unit

Excluded parameters (``dexed_exclusions`` in ``--config``) are not stored and stay at their
defaults, exactly as in ``random_presets.py``. The source presets are pinned to those defaults
*before* they are augmented. As there, the per-parameter ``interval`` in ``dexed.py`` is
ignored: real presets often lie outside it (e.g. ``op*_eg_rate_4`` below 0.45).

The output has the same layout as a search archive (``presets`` plus the ``param_*`` arrays), and
per row: ``source_uid`` and ``source_name`` (the real preset), ``tier``, and ``changed`` (which
columns differ from the source). Silent presets are not filtered out.

    python3 scripts/augment_presets.py --n 10000 --seed 0
    python3 scripts/augment_presets.py --n 10000 --tier-weights 0 0 0 1   # extreme only
    python3 scripts/render_eval_batch_wav.py results/augmented_presets/augmented_presets_n10000_seed0.npz \\
        --subset 10000 --tail-exponent 0
"""

from __future__ import annotations

import argparse
import io
import re
import sqlite3
from pathlib import Path
from typing import NamedTuple

import numpy as np

from qdexplore.config import DEFAULT_CONFIG, PROJECT_ROOT, load_config
from qdexplore.runio import atomic_save_npz
from qdexplore.synth import PresetHelper, parameter_spec

DEFAULT_DB = PROJECT_ROOT / "data" / "dexed_presets.sqlite"
# Rows from this UID on are spinvae2's own noise-augmented presets, not real ones.
FIRST_SYNTHETIC_UID = 400_000

# ── Parameter layout (internal indices, lib/src/data/synths/dexed.py) ─────────
N_PARAMS = 155
CUTOFF, RESONANCE, TUNE, ALGORITHM, FEEDBACK = 0, 1, 3, 4, 5
LFO_SPEED, LFO_DELAY, PMD, AMD, LFO_WAVE, TRANSPOSE, PMS = 7, 8, 9, 10, 12, 13, 14
PITCH_R, PITCH_L = range(15, 19), range(19, 23)
# Offsets inside each 22-parameter operator block
R1, R2, R3, R4, L1, L2, L3, L4, LEVEL, MODE, COARSE, FINE, DETUNE = range(13)
AMS = 19
OP_EDITABLE = (R1, R2, R3, R4, L1, L2, L3, LEVEL, MODE, COARSE, FINE, DETUNE)  # AMS: see edit_routes


def op(k: int, offset: int) -> int:
    """Index of a parameter of operator ``k`` (0-5)."""
    return 23 + 22 * k + offset


JUMPS = [ALGORITHM, TRANSPOSE] + [op(k, o) for k in range(6) for o in (MODE, COARSE)]

# Audible (carrier) operators of algorithms 1-32, measured by soloing each operator.
CARRIERS = (
    (1, 3), (1, 3), (1, 4), (1, 4), (1, 3, 5), (1, 3, 5), (1, 3), (1, 3), (1, 3), (1, 4), (1, 4),
    (1, 3), (1, 3), (1, 3), (1, 3), (1,), (1,), (1,), (1, 4, 5), (1, 2, 4), (1, 2, 4, 5), (1, 3, 4, 5),
    (1, 2, 4, 5), (1, 2, 3, 4, 5), (1, 2, 3, 4, 5), (1, 2, 4), (1, 2, 4), (1, 3, 6), (1, 2, 3, 5),
    (1, 2, 3, 6), (1, 2, 3, 4, 5), (1, 2, 3, 4, 5, 6),
)


# ── Tuning ────────────────────────────────────────────────────────────────────
class Tier(NamedTuple):
    sigma: float
    weight: float  # default share of the presets
    jump_weight: float
    min_edits: int = 0  # added to the geometric number of edits
    route_boost: float = 1.0


# Sigma and weight of the first three are AutoSynth's. Algorithm, transpose, mode and coarse ratio
# make a large audible jump whatever sigma is, so jump_weight scales how often a tier picks them.
TIERS = {
    "local": Tier(0.018, 0.6, 0.2),
    "medium": Tier(0.055, 0.3, 0.7),
    "strong": Tier(0.14, 0.1, 1.5),
    "extreme": Tier(0.25, 0.0, 3.0, min_edits=15, route_boost=2.0),
}
EDIT_GEOMETRIC_P = 0.1
MAX_EDITS = 40
ROUTE_EDIT_PROBABILITY = 0.25
LABEL_UNIFORM_PROBABILITY = 0.3  # share of source presets drawn label-first, so rare labels show up more
GATE, INACTIVE, GLOBAL = 0.42, 0.16, 0.3  # AutoSynth's weights: on-switch / inaudible now / global
SILENT_LEVEL = 0.25  # envelope levels below this are more than 55 dB down

# Per-parameter multiplier on the tier's sigma
SIGMA_SCALE = {CUTOFF: 2.0, RESONANCE: 2.0, LFO_DELAY: 2.0,
               **{i: 2.0 for i in PITCH_R}, **{i: 0.5 for i in PITCH_L}}  # pitch level: 37 cents per step
OP_SIGMA_SCALE = {R1: 2.0, R2: 2.0, R3: 2.0, L2: 1.5, L3: 2.0}


def n_steps(i: int) -> int | None:
    """Number of steps on Dexed's own grid, or None for the three truly continuous parameters."""
    if i in (CUTOFF, RESONANCE, TUNE):
        return None
    return 49 if i == TRANSPOSE else 100


# ── Source presets ────────────────────────────────────────────────────────────
class SourcePresets:
    """Real presets with all ``N_PARAMS`` internal parameters, excluded ones pinned to defaults."""

    def __init__(self, db: Path, preset_helper: PresetHelper):
        if not db.is_file():
            raise SystemExit(f"{db} not found")
        with open(db, "rb") as f:
            if f.read(15) != b"SQLite format 3":
                raise SystemExit(f"{db} is not an SQLite database (a Git LFS pointer?)")
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            db_names = [r[0] for r in con.execute("SELECT name FROM param ORDER BY index_param")]
            rows = con.execute(
                "SELECT index_preset, name, labels, pickled_params_np_array FROM preset "
                "WHERE index_preset < ? ORDER BY index_preset", (FIRST_SYNTHETIC_UID,)).fetchall()
        finally:
            con.close()
        self._check_layout(db_names, preset_helper)

        self.uids = np.array([r[0] for r in rows], dtype=np.int64)
        self.names = np.array([str(r[1]) for r in rows])
        labels = np.array([str(r[2]) for r in rows])
        self.rows_by_label = [np.flatnonzero(labels == label) for label in np.unique(labels)]
        x = np.stack([np.load(io.BytesIO(r[3]), allow_pickle=False) for r in rows]).astype(np.float64)
        x[:, preset_helper.excl_parameters_idx] = preset_helper.excl_parameters_val
        self.params = x

        # Real values to draw from when an edit switches something on
        levels = np.round(x[:, PITCH_L] * 99)
        self.moving_pitch_rates = x[(levels != levels[:, :1]).any(axis=1)][:, PITCH_R]
        ops = x[:, 23:].reshape(-1, 22)
        self.fine_pool = ops[(ops[:, FINE] > 0) & (ops[:, MODE] < 0.5), FINE]
        self.level_pool = ops[ops[:, LEVEL] > 0.5, LEVEL]
        self.eg_pools = {o: ops[ops[:, o] > SILENT_LEVEL + 0.01, o] for o in (L1, L2, L3)}

    @staticmethod
    def _check_layout(db_names: list[str], preset_helper: PresetHelper) -> None:
        """The database order must be the internal order; only ``middle_c`` is named differently."""
        def norm(s: str) -> str:
            return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_").replace("middle_c", "transpose")

        internal = [norm(p.name) for p in sorted(preset_helper.parameters, key=lambda p: p.index)]
        if [norm(n) for n in db_names] != internal or len(internal) != N_PARAMS:
            raise SystemExit("The database parameters do not match lib/src/data/synths/dexed.py")

    def draw_row(self, rng: np.random.Generator) -> int:
        if rng.random() < LABEL_UNIFORM_PROBABILITY:
            return int(rng.choice(self.rows_by_label[rng.integers(len(self.rows_by_label))]))
        return int(rng.integers(len(self.uids)))


# ── Augmentation ──────────────────────────────────────────────────────────────
class PresetAugmenter:
    def __init__(self, source: SourcePresets, preset_helper: PresetHelper):
        self.source = source
        self.excluded = np.asarray(preset_helper.excl_parameters_idx, dtype=int)

    def augment(self, rng: np.random.Generator, source: np.ndarray, tier: Tier) -> np.ndarray:
        x = source.copy()
        w = self.weights(x)
        w[JUMPS] *= tier.jump_weight
        n = min(tier.min_edits + int(rng.geometric(EDIT_GEOMETRIC_P)), MAX_EDITS, np.count_nonzero(w))
        for i in np.sort(rng.choice(N_PARAMS, size=n, replace=False, p=w / w.sum())):
            self.mutate(rng, x, int(i), tier.sigma)
        if rng.random() < ROUTE_EDIT_PROBABILITY * tier.route_boost:
            self.edit_routes(rng, x)
        x[self.excluded] = source[self.excluded]  # coupled edits may have touched one
        return x

    # Which parameters

    def weights(self, x: np.ndarray) -> np.ndarray:
        """AutoSynth down-weights parameters of switched-off modules. The DX7 has few real switches,
        so "off" is worked out from the values that silence a parameter."""
        w = np.zeros(N_PARAMS)
        lfo_live = (x[PMD] > 0 and x[PMS] > 0) or (x[AMD] > 0 and any(x[op(k, AMS)] > 0 for k in range(6)))
        w[CUTOFF] = 1.0
        w[RESONANCE] = 1.0 if x[CUTOFF] < 0.99 else 0.0  # no effect with the filter fully open
        w[[TUNE, TRANSPOSE]] = GLOBAL
        w[[ALGORITHM, FEEDBACK]] = 1.0
        w[[LFO_SPEED, LFO_DELAY, LFO_WAVE]] = 1.0 if lfo_live else INACTIVE
        w[PITCH_R] = w[PITCH_L] = INACTIVE if self.pitch_is_flat(x) else 1.0
        w[PITCH_L[2]] = 0.0  # sustain pitch: only detunes the whole note

        carriers = self.carriers(x)
        for k in range(6):
            v = dict.fromkeys(OP_EDITABLE, 1.0)
            # A rate only matters when its segment travels between two different levels
            for rate, a, b in ((R1, L4, L1), (R2, L1, L2), (R3, L2, L3), (R4, L3, L4)):
                if abs(x[op(k, a)] - x[op(k, b)]) < 0.005:
                    v[rate] = INACTIVE
            for level in (L1, L2, L3):  # raising a near-silent stage is an on-switch, not a small step
                if x[op(k, level)] < SILENT_LEVEL:
                    v[level] = INACTIVE
            fixed = x[op(k, MODE)] > 0.5
            v[MODE] = GATE if fixed else GATE / 4  # keeps roughly the real share of fixed operators
            v[COARSE] = INACTIVE if fixed else (0.5 if k + 1 in carriers else 1.0)
            if x[op(k, FINE)] == 0 and not fixed:
                v[FINE] = INACTIVE  # 0 means an exact harmonic ratio
            if x[op(k, LEVEL)] == 0:  # silent operator: its level is the on-switch
                v = {o: INACTIVE * m for o, m in v.items()} | {LEVEL: GATE}
            for o, m in v.items():
                w[op(k, o)] = m
        w[self.excluded] = 0.0
        return w

    # How each one changes

    def mutate(self, rng, x, i, sigma):
        if i == ALGORITHM:
            x[i] = self.similar_algorithm(rng, x[i])
        elif i == LFO_WAVE:  # S&H (5) is excluded in dexed.py: it renders differently every time
            x[i] = rng.choice([c for c in range(5) if c != round(x[i] * 5)]) / 5
        elif i == TRANSPOSE:  # 97% of real presets sit on an octave
            old = round(x[i] * 48)
            x[i] = rng.choice([c for c in (old - 12, old + 12) if 0 <= c <= 48]) / 48
        elif i == FEEDBACK:
            x[i] = self.ordered(rng, x[i], 8, sigma * 8 * 1.8)
        elif i == CUTOFF:
            was_open = x[i] >= 0.99
            x[i] = max(self.gaussian(rng, x[i], i, sigma * SIGMA_SCALE[i]), 0.2)
            if was_open and x[i] < 0.99 and rng.random() < 0.5:  # resonance can now be heard
                x[RESONANCE] = rng.beta(1.5, 3.5)
        elif i in PITCH_L:
            was_flat = self.pitch_is_flat(x)
            x[i] = self.gaussian(rng, x[i], i, sigma * SIGMA_SCALE[i])
            if was_flat:  # give the new pitch movement the speed of a real one
                x[PITCH_R] = rng.choice(self.source.moving_pitch_rates)
        elif i < 23:
            x[i] = self.gaussian(rng, x[i], i, sigma * SIGMA_SCALE.get(i, 1.0))
        else:
            self.mutate_operator(rng, x, *divmod(i - 23, 22), sigma)

    def mutate_operator(self, rng, x, k, o, sigma):
        i = op(k, o)
        fixed = x[op(k, MODE)] > 0.5
        if o == MODE:
            self.flip_mode(x, k)
        elif o == COARSE and fixed:  # fixed mode only uses coarse % 4: 1, 10, 100 or 1000 Hz
            x[i] = self.ordered(rng, (round(x[i] * 31) % 4) / 31, 4, 1.0, scale=31)
        elif o == COARSE:
            x[i] = self.ordered(rng, x[i], 32, sigma * 32 * 0.5)
        elif o == DETUNE:
            x[i] = self.ordered(rng, x[i], 15, sigma * 15 * 1.8)
        elif o == FINE and x[i] == 0 and not fixed:  # leave the harmonic grid for a ratio real presets use
            x[i] = rng.choice(self.source.fine_pool)
        elif o == FINE:
            x[i] = self.gaussian(rng, x[i], i, sigma * (1.0 if fixed else 0.3))
        elif o in (L1, L2, L3) and x[i] < SILENT_LEVEL:
            x[i] = rng.choice(self.source.eg_pools[o])
        elif o == LEVEL and x[i] == 0:  # operator switched on, plus 1-2 of its own parameters
            x[i] = rng.choice(self.source.level_pool)
            for extra in rng.choice((R2, R3, L2, L3, COARSE, DETUNE), size=rng.integers(1, 3), replace=False):
                self.mutate_operator(rng, x, k, int(extra), max(sigma, 0.045))
        else:
            new = self.gaussian(rng, x[i], i, sigma * OP_SIGMA_SCALE.get(o, 1.0))
            if o == R1:  # below about 25 the attack takes seconds, longer than the note
                new = max(new, min(x[i], 25 / 99))
            elif o in (L1, L2, L3):
                new = self.next_level_pair(x[i], new)
            elif o == LEVEL and self.is_loudest_carrier(x, k):
                new = max(new, min(x[i], 70 / 99))  # 0.75 dB per step
            x[i] = new

    @staticmethod
    def gaussian(rng, value, i, sigma):
        """Reflected Gaussian step on Dexed's grid. Always moves by at least one step."""
        v = value + rng.normal(0.0, sigma)
        while not 0.0 <= v <= 1.0:
            v = -v if v < 0 else 2.0 - v
        steps = n_steps(i)
        if steps is None:
            return float(v)
        old, new = round(value * (steps - 1)), round(v * (steps - 1))
        if new == old:
            new = old + (1 if old == 0 else -1 if old == steps - 1 else int(rng.choice((-1, 1))))
        return new / (steps - 1)

    @staticmethod
    def ordered(rng, value, steps, step_sigma, scale=None):
        """AutoSynth's rule for ordered classes: at least one class of spread, never a no-op."""
        scale = scale or steps - 1
        old = round(value * scale)
        new = int(np.clip(round(rng.normal(old, max(1.0, step_sigma))), 0, steps - 1))
        if new == old:
            new = old + (1 if old == 0 else -1 if old == steps - 1 else int(rng.choice((-1, 1))))
        return new / scale

    @staticmethod
    def next_level_pair(old, new):
        """Dexed halves operator envelope levels, so 98 and 99 (96 and 97, ...) render identically.
        A move inside a pair is extended to the nearest level of the next pair."""
        a, b = round(old * 99), round(new * 99)
        if a // 2 == b // 2:
            b = a // 2 * 2 + 2 if b > a and a < 98 else a // 2 * 2 - 1
        return b / 99

    @staticmethod
    def similar_algorithm(rng, value):
        """Prefers algorithms with the same carriers: each role change is 4x less likely."""
        old = round(value * 31)
        w = np.array([4.0 ** -len(set(c) ^ set(CARRIERS[old])) for c in CARRIERS])
        w[old] = 0.0
        return rng.choice(32, p=w / w.sum()) / 31

    @staticmethod
    def flip_mode(x, k):
        """Ratio <-> fixed frequency, keeping the operator's frequency at middle C.
        Ratio: f0 * coarse * (1 + fine/100), coarse 0 = 0.5. Fixed: 10 ** (coarse % 4 + fine/100) Hz."""
        f0 = 261.63 * 2 ** ((round(x[TRANSPOSE] * 48) - 24) / 12)
        coarse, fine = round(x[op(k, COARSE)] * 31), round(x[op(k, FINE)] * 99)
        if x[op(k, MODE)] < 0.5:
            f = f0 * (coarse or 0.5) * (1 + fine / 100)
            c, fi = divmod(round(np.clip(np.log10(f), 0, 3.99) * 100), 100)
            x[op(k, MODE)] = 1.0
        else:
            ratio = 10 ** (coarse % 4 + fine / 100) / f0
            c = int(np.clip(np.floor(ratio), 0, 31))
            fi = int(np.clip(round((ratio / (c or 0.5) - 1) * 100), 0, 99))
            x[op(k, MODE)] = 0.0
        x[op(k, COARSE)], x[op(k, FINE)] = c / 31, fi / 99

    @staticmethod
    def carriers(x):
        return CARRIERS[round(x[ALGORITHM] * 31)]

    def is_loudest_carrier(self, x, k):
        carriers = self.carriers(x)
        return k + 1 in carriers and x[op(k, LEVEL)] >= max(x[op(c - 1, LEVEL)] for c in carriers)

    @staticmethod
    def pitch_is_flat(x):
        return np.ptp(np.round(x[PITCH_L] * 99)) == 0

    # LFO routes

    def edit_routes(self, rng, x) -> None:
        """The DX7's modulation matrix has 7 routes, all from the LFO: to pitch (depth PMD x sensitivity
        PMS) and to each operator's level (AMD x its AMS). Operations and odds are AutoSynth's."""
        for _ in range(min(int(rng.geometric(0.55)), 5)):
            live = [k for k in range(6) if x[AMD] > 0 and x[op(k, AMS)] > 0]
            if x[PMD] > 0 and x[PMS] > 0:
                live.append("pitch")
            dead = [r for r in (*range(6), "pitch") if r not in live]
            action = "add" if not live else str(
                rng.choice(("tweak", "add", "delete", "rewire"), p=(0.46, 0.27, 0.12, 0.15)))
            if action == "add":
                # Real presets have vibrato 4x more often than tremolo: 1 in 5 additions may start a
                # tremolo, an existing tremolo may always spread to more operators
                if live in ([], ["pitch"]) and rng.random() > 0.2:
                    dead = [r for r in dead if r == "pitch"]
                if dead:
                    self.connect(rng, x, dead[rng.integers(len(dead))])
                    continue
                if not live:
                    continue
                action = "tweak"
            route = live[rng.integers(len(live))]
            if action == "tweak":
                depth = PMD if route == "pitch" else AMD
                if route != "pitch" and rng.random() < 0.5:
                    a = op(route, AMS)
                    x[a] = np.clip(round(x[a] * 3) + rng.choice((-1, 1)), 1, 3) / 3
                else:
                    x[depth] = max(self.gaussian(rng, x[depth], depth, 0.1), 1 / 99)
            else:
                x[PMD if route == "pitch" else op(route, AMS)] = 0.0
                if action == "rewire":
                    targets = [r for r in dead if r != "pitch"] if route != "pitch" or rng.random() < 0.2 else []
                    self.connect(rng, x, targets[rng.integers(len(targets))] if targets else "pitch")

    @staticmethod
    def connect(rng, x, route) -> None:
        """A route needs a depth and a sensitivity. Only the missing half is filled in."""
        depth, sens = (PMD, PMS) if route == "pitch" else (AMD, op(route, AMS))
        if x[depth] == 0:
            x[depth] = max(1, round((0.7 * rng.beta(1.5, 3.5) + 0.04) * 99)) / 99
        if x[sens] == 0:  # vibrato sensitivity odds follow real presets
            x[sens] = (rng.choice((1, 2, 3, 4), p=(0.32, 0.27, 0.35, 0.06)) / 7 if route == "pitch"
                       else rng.integers(1, 4) / 3)


def to_used_columns(params: np.ndarray, preset_helper: PresetHelper) -> np.ndarray:
    """Used-parameter columns, discrete ones snapped to their nearest valid ``cat_values``."""
    out = params[:, preset_helper.used_parameters_absolute_idx].copy()
    for j, p in enumerate(preset_helper.used_parameters):
        if p.cardinality != -1:
            values = np.asarray(p.cat_values, dtype=np.float64)
            out[:, j] = values[np.abs(out[:, j, None] - values).argmin(axis=1)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=10000, help="Number of presets (default 10000)")
    ap.add_argument("--seed", type=int, default=42, help="RNG seed (default 42)")
    ap.add_argument(
        "--tier-weights",
        type=float,
        nargs=len(TIERS),
        metavar=tuple(t.upper() for t in TIERS),
        default=[t.weight for t in TIERS.values()],
        help="Relative share of each strength tier (default 0.6 0.3 0.1 0)",
    )
    ap.add_argument("--db", type=Path, default=DEFAULT_DB, help="Preset database (default data/dexed_presets.sqlite)")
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
        help="Output .npz (default results/augmented_presets/augmented_presets_n<N>_seed<S>.npz)",
    )
    args = ap.parse_args()
    if args.n <= 0:
        raise SystemExit("--n must be positive")
    tier_p = np.asarray(args.tier_weights)
    if tier_p.min() < 0 or tier_p.sum() <= 0:
        raise SystemExit("--tier-weights must be non-negative and not all zero")

    cfg = load_config(args.config)
    preset_helper = PresetHelper(
        synth_name=str(cfg["synth_name"]),
        parameters_to_exclude=tuple(cfg["dexed_exclusions"]),
    )
    source = SourcePresets(args.db, preset_helper)
    augmenter = PresetAugmenter(source, preset_helper)

    rng = np.random.default_rng(args.seed)
    tiers = rng.choice(list(TIERS), size=args.n, p=tier_p / tier_p.sum())
    rows = np.array([source.draw_row(rng) for _ in range(args.n)])
    augmented = np.stack([augmenter.augment(rng, source.params[r], TIERS[t]) for r, t in zip(rows, tiers)])
    presets = to_used_columns(augmented, preset_helper)
    changed = np.abs(presets - to_used_columns(source.params[rows], preset_helper)) > 1e-6

    out = args.out or (
        PROJECT_ROOT / "results" / "augmented_presets" / f"augmented_presets_n{args.n}_seed{args.seed}.npz"
    )
    atomic_save_npz(
        out,
        presets=presets,
        source_uid=source.uids[rows],
        source_name=source.names[rows],
        tier=tiers,
        changed=changed,
        seed=np.array(args.seed, dtype=np.int64),
        config=np.array(str(args.config)),
        **parameter_spec(preset_helper),
    )

    print(f"Source presets: {len(source.uids)}; used params: {preset_helper.num_used_parameters}; "
          f"excluded at default: {len(preset_helper.excl_parameters_idx)}")
    print("Tiers: " + ", ".join(f"{t}={np.count_nonzero(tiers == t)}" for t in TIERS)
          + f"; changed params per preset: median {np.median(changed.sum(axis=1)):.0f}")
    print(f"Wrote {args.n} presets to {out}")


if __name__ == "__main__":
    main()
