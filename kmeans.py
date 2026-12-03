"""Step 3 & Step 4: From-scratch K-Means clustering and image segmentation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class KMeansResult:
    """Outputs produced by fitting K-Means and segmenting an image."""

    centroids: np.ndarray
    labels: np.ndarray
    segmented_pixels: np.ndarray
    segmented_feature_image: np.ndarray
    n_iter: int
    converged: bool
    inertia: float


class KMeansSegmenter:
    """From-scratch K-Means clustering implementation for image segmentation."""

    def __init__(
        self,
        k: int = 5,
        max_iter: int = 100,
        tol: float = 1e-4,
        seed: Optional[int] = 42,
        chunk_size: int = 50000,
    ) -> None:
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}.")
        if max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {max_iter}.")
        if tol < 0:
            raise ValueError(f"tol must be >= 0, got {tol}.")

        self.k = int(k)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.seed = seed
        self.chunk_size = int(chunk_size)

        self.centroids_: Optional[np.ndarray] = None
        self.labels_: Optional[np.ndarray] = None
        self.n_iter_: int = 0
        self.converged_: bool = False
        self.inertia_: float = 0.0

    def initialize_centroids(
        self, pixels: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Initialize K random centroids representing cluster mean colors."""
        unique_pixels = np.unique(pixels, axis=0)
        if len(unique_pixels) >= self.k:
            indices = rng.choice(len(unique_pixels), size=self.k, replace=False)
            return unique_pixels[indices].astype(np.float64, copy=True)

        replace = len(pixels) < self.k
        indices = rng.choice(len(pixels), size=self.k, replace=replace)
        return pixels[indices].astype(np.float64, copy=True)

    def assign_clusters(
        self, pixels: np.ndarray, centroids: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        """Assign each pixel to the nearest centroid using Euclidean distance.

        Processes pixels in chunks so memory stays bounded even for large images.
        Returns (labels, inertia).
        """
        n_pixels = pixels.shape[0]
        labels = np.empty(n_pixels, dtype=np.int64)
        total_sq_dist = 0.0

        for start in range(0, n_pixels, self.chunk_size):
            end = min(start + self.chunk_size, n_pixels)
            batch = pixels[start:end]
            # Euclidean distance: sqrt(sum((x - c)^2)) across color channels
            diff = batch[:, np.newaxis, :] - centroids[np.newaxis, :, :]
            euclid_dists = np.linalg.norm(diff, axis=2)
            batch_labels = np.argmin(euclid_dists, axis=1)
            labels[start:end] = batch_labels
            min_dists = euclid_dists[np.arange(end - start), batch_labels]
            total_sq_dist += float(np.sum(min_dists ** 2))

        return labels, total_sq_dist

    def update_centroids(
        self,
        pixels: np.ndarray,
        labels: np.ndarray,
        prev_centroids: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Update each centroid as the mean of pixels assigned to its cluster."""
        n_features = pixels.shape[1]
        new_centroids = np.empty((self.k, n_features), dtype=np.float64)

        for cluster_idx in range(self.k):
            mask = labels == cluster_idx
            if np.any(mask):
                new_centroids[cluster_idx] = pixels[mask].mean(axis=0)
            else:
                # Empty-cluster fallback: pick a random pixel so no NaN arises
                rand_idx = int(rng.integers(0, pixels.shape[0]))
                new_centroids[cluster_idx] = pixels[rand_idx]

        return new_centroids

    def fit(self, pixels: np.ndarray) -> "KMeansSegmenter":
        """Run iterative assignment and update steps until convergence."""
        data = np.asarray(pixels, dtype=np.float64)
        if data.ndim != 2 or data.shape[0] == 0:
            raise ValueError(
                f"Expected non-empty 2D pixel array (N, C), got shape {data.shape}."
            )

        rng = np.random.default_rng(self.seed)
        centroids = self.initialize_centroids(data, rng)
        labels = np.zeros(data.shape[0], dtype=np.int64)
        converged = False
        inertia = 0.0
        iteration = 0

        for iteration in range(1, self.max_iter + 1):
            new_labels, inertia = self.assign_clusters(data, centroids)
            new_centroids = self.update_centroids(data, new_labels, centroids, rng)

            centroid_shift = float(
                np.max(np.linalg.norm(new_centroids - centroids, axis=1))
            )
            labels_unchanged = iteration > 1 and np.array_equal(new_labels, labels)

            centroids = new_centroids
            labels = new_labels

            if centroid_shift <= self.tol or labels_unchanged:
                converged = True
                break

        # Final assignment aligned with the final updated centroids
        labels, inertia = self.assign_clusters(data, centroids)

        self.centroids_ = centroids
        self.labels_ = labels
        self.n_iter_ = iteration
        self.converged_ = converged
        self.inertia_ = inertia
        return self

    def segment(
        self, pixels: np.ndarray, image_shape: Tuple[int, int, int]
    ) -> KMeansResult:
        """Fit K-Means, replace pixels with centroid colors, and reshape to image."""
        self.fit(pixels)
        assert self.centroids_ is not None and self.labels_ is not None

        # Step 4: Replace each pixel with its assigned centroid color and reshape
        segmented_pixels = self.centroids_[self.labels_]
        segmented_feature_image = segmented_pixels.reshape(image_shape)

        return KMeansResult(
            centroids=self.centroids_,
            labels=self.labels_,
            segmented_pixels=segmented_pixels,
            segmented_feature_image=segmented_feature_image,
            n_iter=self.n_iter_,
            converged=self.converged_,
            inertia=self.inertia_,
        )
