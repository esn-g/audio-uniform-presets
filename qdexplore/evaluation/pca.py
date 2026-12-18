"""PCA of audio embeddings -> QD measure space (load / train / cache + ranges)."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.decomposition import PCA


def load_embeddings(paths: list[str]) -> np.ndarray:
    arrays = []
    for path in paths:
        emb = torch.load(path, map_location="cpu", weights_only=True).numpy()
        print(f"  {Path(path).parent.name}: {emb.shape}")
        arrays.append(emb)
    combined = np.concatenate(arrays, axis=0)
    print(f"  Combined: {combined.shape}")
    return combined


def train_pca(embeddings: np.ndarray, n_dims: int) -> PCA:
    pca = PCA(n_components=n_dims)
    pca.fit(embeddings)
    print(f"  Explained variance ratio: {pca.explained_variance_ratio_}")
    print(f"  Total explained variance: {pca.explained_variance_ratio_.sum():.4f}")
    return pca


def compute_measure_ranges(pca: PCA, embeddings: np.ndarray) -> list[tuple[float, float]]:
    projected = pca.transform(embeddings)
    span = projected.max(axis=0) - projected.min(axis=0)
    padding = 0.5 * span
    return list(zip(projected.min(axis=0) - padding, projected.max(axis=0) + padding))


def get_or_train_pca(
    pca_model_path: Path,
    embedding_paths: list[str],
    n_pca_dims: int,
) -> tuple[PCA, list[tuple[float, float]]]:
    """Load cached ``{pca, ranges}`` joblib, or train from seed embeddings + cache."""
    if pca_model_path.exists():
        print(f"Loading PCA from {pca_model_path}")
        cached = joblib.load(pca_model_path)
        if isinstance(cached, dict):
            return cached["pca"], cached["ranges"]
        print("  Legacy cache (no ranges), retraining...")

    print("Training PCA on seed embeddings...")
    embeddings = load_embeddings(embedding_paths)
    pca = train_pca(embeddings, n_pca_dims)
    ranges = compute_measure_ranges(pca, embeddings)
    pca_model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pca": pca, "ranges": ranges}, pca_model_path)
    print(f"PCA + ranges saved to {pca_model_path}")
    return pca, ranges
