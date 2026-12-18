"""Build (train + cache) a PCA model of a chosen dimensionality, without running
a search.

``qdexplore.evaluation.pca.get_or_train_pca`` trains and caches a ``{pca, ranges}`` joblib
only when the target file does not already exist. So creating a PCA of a new
dimension is just: pick a new ``--out`` path (and ``--n-dims``) and run this.

Usage (on the server, from novelty_search/):

    # Train a 8-D PCA from the embeddings listed in the config, to a new file:
    python3 scripts/build_pca.py --config configs/base.yaml --n-dims 8 \
        --out data/pca/pca_model_clap_8d.joblib

    # Use the config's own n_pca_dims / pca_model_path as-is:
    python3 scripts/build_pca.py --config configs/experiments/nslc/nslc_catcma_2imp.yaml

    # Overwrite an existing cache (e.g. to retrain after changing embeddings):
    python3 scripts/build_pca.py --config configs/base.yaml --n-dims 8 \
        --out data/pca/pca_model_clap_8d.joblib --force

Then point an experiment at it by overriding two keys in its YAML:

    n_pca_dims: 8
    pca_model_path: data/pca/pca_model_clap_8d.joblib

Paths are relative to the novelty_search/ script directory unless absolute.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from qdexplore.config import DEFAULT_CONFIG, load_config, resolve_path
from qdexplore.evaluation.pca import get_or_train_pca


def main() -> None:
    ap = argparse.ArgumentParser(description="Train + cache a PCA model of a given dimension.")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                    help="Config providing embedding_paths (and default n_pca_dims / pca_model_path).")
    ap.add_argument("--n-dims", type=int, default=None,
                    help="PCA dimensionality (default: config n_pca_dims).")
    ap.add_argument("--out", type=str, default=None,
                    help="Output .joblib path (default: config pca_model_path).")
    ap.add_argument("--force", action="store_true",
                    help="Delete the output file first so it is retrained.")
    args = ap.parse_args()

    cfg = load_config(args.config)
    n_dims = int(args.n_dims if args.n_dims is not None else cfg["n_pca_dims"])
    out = resolve_path(args.out if args.out is not None else cfg["pca_model_path"])
    embedding_paths = [str(resolve_path(p)) for p in cfg["embedding_paths"]]

    print(f"Config:          {args.config}")
    print(f"n_pca_dims:      {n_dims}")
    print(f"out:             {out}")
    print(f"embedding_paths: {embedding_paths}")

    if args.force and out.exists():
        print(f"--force: removing existing {out}")
        out.unlink()
    if out.exists():
        print(f"NOTE: {out} already exists; loading it (pass --force or a new --out to retrain).")

    pca, ranges = get_or_train_pca(out, embedding_paths, n_dims)
    print(f"\nDone. PCA n_components_={pca.n_components_}, "
          f"total explained variance={float(pca.explained_variance_ratio_.sum()):.4f}")
    print(f"Measure ranges ({len(ranges)} dims) written alongside PCA in {out}")


if __name__ == "__main__":
    main()
