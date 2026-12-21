#!/usr/bin/env python3
"""Embed a folder of WAVs with the configured ``audio_fe`` -> ``(N, D)`` tensor ``.pkl``.

Produces the corpus embeddings a PCA is trained on (``embedding_paths`` in the
config, then ``scripts/build_pca.py``), using the exact extractor code the search
uses, so the PCA and the search measure space come from the same model.

Clips are processed like search renders: mono, resampled to the config's
``sample_rate``, zero-padded / truncated to ``render_duration``. Files are ordered
numerically by stem (``0.wav, 1.wav, ..., 10.wav``), then by name, matching the
ordering used for the existing embedding files.

Example (CLAP2 corpus embeddings + matching PCA), with ``my_clap2.yaml`` a config
that sets ``audio_fe.type: clap2``:

    python3 scripts/embed_wavs.py --config my_clap2.yaml \\
        --audio-dir /path/to/corpus/audio --out data/embeddings/clap2_medium_corpus.pkl
    # then set embedding_paths / pca_model_path in my_clap2.yaml and run
    python3 scripts/build_pca.py --config my_clap2.yaml
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import time
from functools import partial
from math import gcd
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import resample_poly

from qdexplore.config import DEFAULT_CONFIG, load_config
from qdexplore.evaluation.features import build_audio_fe, resolve_device


def wav_paths(audio_dir: Path) -> list[Path]:
    def key(p: Path):
        return (int(p.stem), "") if p.stem.isdigit() else (10**18, p.stem)

    return sorted(audio_dir.glob("*.wav"), key=key)


def load_clip(path: Path, sample_rate: int, n_samples: int) -> np.ndarray:
    sr, y = wavfile.read(path)
    if np.issubdtype(y.dtype, np.integer):
        y = y.astype(np.float32) / float(np.iinfo(y.dtype).max)
    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 2:
        y = y.mean(axis=1)
    if sr != sample_rate:
        g = gcd(int(sr), int(sample_rate))
        y = resample_poly(y, sample_rate // g, sr // g).astype(np.float32)
    out = np.zeros(n_samples, dtype=np.float32)
    out[: min(n_samples, y.size)] = y[:n_samples]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                    help="Config providing audio_fe, sample_rate, render_duration (default configs/base.yaml).")
    ap.add_argument("--audio-dir", type=Path, required=True, help="Folder of .wav files.")
    ap.add_argument("--out", type=Path, required=True, help="Output .pkl (torch float32 tensor, (N, D)).")
    ap.add_argument("--batch-size", type=int, default=None,
                    help="Clips loaded + embedded per step (default: fills every GPU's "
                         "forward chunk once, i.e. chunk size x number of audio_fe devices).")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2),
                    help="Processes that read + resample WAVs while the GPUs embed.")
    ap.add_argument("--device", default=None, help="Override config device (auto|cpu|cuda|mps).")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.device:
        cfg["device"] = args.device
    device = resolve_device(cfg)
    sample_rate = int(cfg["sample_rate"])
    n_samples = int(round(float(cfg["render_duration"]) * sample_rate))

    paths = wav_paths(args.audio_dir)
    if not paths:
        raise SystemExit(f"No .wav files in {args.audio_dir}")
    fe_type = (cfg.get("audio_fe") or {}).get("type", "clap")
    print(f"{len(paths)} WAVs | audio_fe={fe_type} | device={device} | "
          f"{sample_rate} Hz x {n_samples} samples | {args.workers} loader processes")
    fe = build_audio_fe(cfg, device, sample_rate)
    batch_size = args.batch_size or int(getattr(fe, "preferred_batch_size", 256))
    batches = [paths[i:i + batch_size] for i in range(0, len(paths), batch_size)]
    print(f"Batch size {batch_size} ({len(batches)} batches)")

    load = partial(load_clip, sample_rate=sample_rate, n_samples=n_samples)
    chunksize = max(1, batch_size // (4 * args.workers))
    chunks = []
    t0 = time.time()
    done = 0
    # spawn: the parent already holds CUDA contexts and torch threads.
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        # Keep up to two batches loading ahead of the one being embedded.
        pending = [pool.map_async(load, b, chunksize=chunksize) for b in batches[:2]]
        for i in range(len(batches)):
            batch = np.stack(pending.pop(0).get())
            if i + 2 < len(batches):
                pending.append(pool.map_async(load, batches[i + 2], chunksize=chunksize))
            chunks.append(fe(torch.from_numpy(batch)).float().cpu())
            done += len(batch)
            print(f"  {done}/{len(paths)}  ({done / (time.time() - t0):.1f} clips/s)", flush=True)

    emb = torch.cat(chunks, dim=0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(emb, args.out)
    print(f"Wrote {tuple(emb.shape)} embeddings to {args.out}")


if __name__ == "__main__":
    main()
