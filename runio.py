"""Streamlined, non-root-safe IO + graceful exit for ``qd_explore.py``.

This intentionally replaces the ~100-line ``_write_npz_resilient`` of the old
``lehman.py`` engine (cross-filesystem temp files, EXDEV copies, timestamped sibling
spam). The real fix for the "root-owned, unremovable file" problem on the Docker
server is operational, not code:

    Run the container as the host user:  docker run --user "$(id -u):$(id -g)" ...
    Only ever write under the user-owned ``output_dir`` bind mount.

Given that, a single atomic write (temp file in the *same* directory + ``os.replace``)
is all that is needed; if even that fails we log and write directly once.

``GracefulKiller`` turns SIGINT/SIGTERM into a cooperative ``stop`` flag so the
search loop can finish the current iteration and persist results exactly once.
"""

from __future__ import annotations

import json
import os
import signal
import time
from pathlib import Path

import numpy as np


# ===================================================================
# Atomic, non-root-safe save
# ===================================================================

def atomic_save_npz(path: Path, *, compressed: bool = False, **arrays: np.ndarray) -> Path:
    """Write ``arrays`` to ``path`` atomically (temp file + ``os.replace``).

    The temp file is created in the *same* directory as ``path`` so the rename is
    atomic (no cross-filesystem moves). On failure, fall back to a direct,
    non-atomic write so the run does not lose data. Returns the written path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    saver = np.savez_compressed if compressed else np.savez
    tmp = path.with_name(f".{path.stem}.tmp{path.suffix}")
    try:
        with open(tmp, "wb") as f:
            saver(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        return path
    except OSError as e:
        print(f"  [io] atomic save failed ({e}); writing {path.name} directly.", flush=True)
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        with open(path, "wb") as f:
            saver(f, **arrays)
            f.flush()
        return path


def npz_field(arr) -> np.ndarray:
    """Dense, writable, C-contiguous ndarray (pyribs/pandas fields may be read-only)."""
    a = np.asarray(arr, order="C")
    if not a.flags.writeable:
        a = a.copy()
    return a


# ===================================================================
# Per-iteration metrics log (CSV + JSONL, appended)
# ===================================================================

class IterationLogger:
    """Append-only CSV + JSONL metrics log. One row per logged iteration.

    Columns are fixed from the first row's keys. Files live under a user-owned
    ``output_dir`` so they are never root-owned on the host.
    """

    def __init__(self, output_dir: Path, stem: str = "metrics") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.output_dir / f"{stem}.csv"
        self.jsonl_path = self.output_dir / f"{stem}.jsonl"
        self._columns: list[str] | None = None

    def log(self, row: dict) -> None:
        if self._columns is None:
            self._columns = list(row.keys())
            if not self.csv_path.exists():
                with open(self.csv_path, "w") as f:
                    f.write(",".join(self._columns) + "\n")
        with open(self.csv_path, "a") as f:
            f.write(",".join(_fmt(row.get(c)) for c in self._columns) + "\n")
            f.flush()
        with open(self.jsonl_path, "a") as f:
            f.write(json.dumps(row, default=_json_default) + "\n")
            f.flush()


class TimingTracker:
    """Accumulates named per-iteration wall-clock durations and prints an
    averaged breakdown every ``print_every`` iterations.

    Disabled (a no-op) when ``print_every <= 0``, so it can be toggled purely
    from config (e.g. ``timing_every: 0``) without branching at call sites.
    Kept separate from :class:`IterationLogger` since it prints on its own
    cadence and its column set (stage names) may not match the fixed metrics
    CSV schema.
    """

    def __init__(self, print_every: int = 0) -> None:
        self.print_every = int(print_every)
        self._sums: dict[str, float] = {}
        self._n = 0

    @property
    def enabled(self) -> bool:
        return self.print_every > 0

    def add(self, **durations_s: float) -> None:
        if not self.enabled:
            return
        for name, seconds in durations_s.items():
            self._sums[name] = self._sums.get(name, 0.0) + float(seconds)
        self._n += 1

    def maybe_print(self, itr: int) -> None:
        if not self.enabled or self._n == 0 or itr % self.print_every != 0:
            return
        parts = " | ".join(
            f"{name} {self._sums[name] / self._n * 1000:>7.0f}ms" for name in self._sums
        )
        print(
            f"  [timing] avg/iter over last {self._n:>3d} iters | {parts}",
            flush=True,
        )
        self._sums = {}
        self._n = 0


def _fmt(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        if not np.isfinite(v):
            return ""
        return f"{v:.6g}"
    return str(v)


def _json_default(v):
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    return str(v)


# ===================================================================
# Graceful exit
# ===================================================================

class GracefulKiller:
    """Cooperative SIGINT/SIGTERM handler.

    First signal sets ``stop`` (loop exits and saves once). A second signal of
    the same kind restores the default handler so an impatient operator can still
    force-kill. Restores previous handlers on ``__exit__``.
    """

    def __init__(self) -> None:
        self.stop = False
        self._received = 0
        self._prev: dict[int, object] = {}

    def __enter__(self) -> "GracefulKiller":
        for sig in (signal.SIGINT, signal.SIGTERM):
            self._prev[sig] = signal.getsignal(sig)
            signal.signal(sig, self._handle)
        return self

    def __exit__(self, *exc) -> None:
        for sig, prev in self._prev.items():
            try:
                signal.signal(sig, prev)  # type: ignore[arg-type]
            except Exception:
                pass

    def _handle(self, signum, _frame) -> None:
        self._received += 1
        self.stop = True
        name = signal.Signals(signum).name
        if self._received == 1:
            print(f"\n[{name}] stop requested — finishing iteration, then saving once. "
                  f"(repeat to force-quit)", flush=True)
        else:
            # Let a second signal hit the default handler (force quit).
            try:
                signal.signal(signum, signal.SIG_DFL)
            except Exception:
                pass


def timestamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S")
