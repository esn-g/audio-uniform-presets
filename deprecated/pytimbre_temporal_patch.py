"""
Work around PyTimbre TemporalMetrics.calculate_log_attack when the energy envelope
has a non-unique maximum: ``int(0.5 * (array + scalar))`` raises TypeError, which
then propagates as NaNs for several TEE globals.

Replaces ``TemporalMetrics.calculate_log_attack`` with a copy of the library
implementation that uses the first global-max envelope index (stable choice).

Vendored from ``timbre/pytimbre_temporal_patch.py`` for Docker builds that only COPY
the ``novelty_search/`` folder.
"""

from __future__ import annotations

import sys
from typing import Callable, Optional

import numpy as np

_applied: bool = False
_original: Optional[Callable] = None


def _calculate_log_attack_fixed(self):
    if self.normal_signal_envelope is None:
        self._calculate_signal_envelope()

    noise_threshold = 0.15
    decrease_threshold = 0.4
    percent_step = 0.1

    position_value = np.nonzero(self.normal_signal_envelope > noise_threshold)[0]
    start_attack_position, end_attack_position = self._find_attack_endpoints(
        position_value, percent_step, method=3
    )

    if start_attack_position == end_attack_position:
        start_attack_position -= 1
    elif start_attack_position < 0 or end_attack_position < 0:
        for method_index in range(1, 3):
            start_attack_position, end_attack_position = self._find_attack_endpoints(
                position_value, percent_step, method=method_index
            )
            if start_attack_position >= 0 and end_attack_position > 0:
                break
        if not (start_attack_position >= 0 and end_attack_position > 0):
            raise ValueError("There was a problem determining the starting/ending index of the attack")

    rise_time_n = end_attack_position - start_attack_position
    log_attack_time = np.log10(rise_time_n / self.sample_rate)

    start_attack_position = int(np.round(start_attack_position))
    end_attack_position = int(np.round(end_attack_position))

    if end_attack_position <= start_attack_position or end_attack_position == start_attack_position:
        end_attack_position = start_attack_position + 1

    threshold_value = np.arange(0.1, 1.1, 0.1)
    threshold_value *= np.max(self.normal_signal_envelope[start_attack_position:end_attack_position])
    threshold_position_seconds = np.zeros(np.size(threshold_value))
    for i in range(len(threshold_value)):
        idx = np.nonzero(
            self.normal_signal_envelope[start_attack_position:end_attack_position] >= threshold_value[i]
        )[0]

        if len(idx) > 0:
            threshold_position_seconds[i] = idx[0] / self.sample_rate

    slopes = np.divide(
        np.diff(threshold_value),
        np.diff(threshold_position_seconds) + sys.float_info.epsilon,
    )

    thresholds = (threshold_value[:-1] + threshold_value[1:]) / 2
    weights = np.exp(-(thresholds - 0.5) ** 2 / (0.5**2))
    increase = np.sum(np.dot(slopes, weights)) / np.sum(weights)

    env_max_candidates = np.nonzero(self.normal_signal_envelope == np.max(self.normal_signal_envelope))[0]
    peak_ix = int(env_max_candidates[0]) if env_max_candidates.size > 0 else int(start_attack_position)
    envelope_max_index = int(np.round(0.5 * (peak_ix + end_attack_position)))

    stop_candidates = np.nonzero(self.normal_signal_envelope > decrease_threshold)[0]
    if stop_candidates.size == 0:
        stop_position = len(self.normal_signal_envelope) - 1
    else:
        stop_position = int(stop_candidates[-1])

    if envelope_max_index == stop_position:
        if stop_position < len(self.normal_signal_envelope):
            stop_position += 1
        elif envelope_max_index > 1:
            envelope_max_index -= 1

    X = np.arange(envelope_max_index, stop_position) / self.sample_rate
    x_index = np.arange(envelope_max_index, stop_position)
    env = self.normal_signal_envelope[x_index].copy()
    env[env <= 0] = np.finfo(env.dtype).eps
    Y = np.log(env)
    y_matrix = np.array([np.sum(Y), np.sum(X * Y)])
    x_matrix = np.array([len(X), np.sum(X), np.sum(X), np.sum(X**2)]).reshape((2, 2))
    polynomial_fit = np.linalg.pinv(x_matrix).dot(y_matrix)
    decrease = polynomial_fit[0]

    addresses = np.array([start_attack_position, envelope_max_index, 0, 0, stop_position]) / self.sample_rate

    return log_attack_time, increase, decrease, addresses


def apply_temporal_log_attack_patch() -> None:
    global _applied, _original
    if _applied:
        return
    from pytimbre.timbre_features.metrics.temporal import TemporalMetrics

    _original = TemporalMetrics.calculate_log_attack
    TemporalMetrics.calculate_log_attack = _calculate_log_attack_fixed
    _applied = True


def scalar_float(v) -> float:
    """Coerce numpy / Python scalars to float without failing on 0-d arrays."""
    try:
        a = np.asarray(v, dtype=np.float64).ravel()
        if a.size == 0:
            return float("nan")
        return float(a[0])
    except Exception:
        return float("nan")
