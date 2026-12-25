"""Leakage-free background centering, optional PCA/whitening, and L2 frame calibration."""

from __future__ import annotations

from pathlib import Path

import numpy as np


class FeatureCalibrator:
    """Applies dev-fitted mean centering, optional PCA projection, and L2 normalization."""

    def __init__(
        self,
        mean: np.ndarray | None = None,
        pca_matrix: np.ndarray | None = None,
        *,
        normalize_frames: bool = True,
        tag: str = "raw",
    ) -> None:
        self.mean = np.asarray(mean, dtype=np.float32) if mean is not None else None
        self.pca_matrix = (
            np.asarray(pca_matrix, dtype=np.float32) if pca_matrix is not None else None
        )
        self.normalize_frames = normalize_frames
        self.tag = tag

        if self.mean is not None and self.mean.ndim != 1:
            raise ValueError(f"Expected 1D mean vector, got shape {self.mean.shape}")
        if self.pca_matrix is not None and self.pca_matrix.ndim != 2:
            raise ValueError(f"Expected 2D PCA matrix [D, k], got shape {self.pca_matrix.shape}")
        if (
            self.mean is not None
            and self.pca_matrix is not None
            and self.mean.shape[0] != self.pca_matrix.shape[0]
        ):
            raise ValueError("Mean vector and PCA matrix input dimension mismatch")

    @property
    def output_dim(self) -> int | None:
        if self.pca_matrix is not None:
            return int(self.pca_matrix.shape[1])
        if self.mean is not None:
            return int(self.mean.shape[0])
        return None

    @classmethod
    def fit(
        cls,
        frame_sequences: list[np.ndarray],
        *,
        center: bool = True,
        pca_dim: int | None = None,
        whiten: bool = False,
        whiten_eps: float = 1e-4,
        normalize_frames: bool = True,
        tag: str | None = None,
    ) -> FeatureCalibrator:
        """Fit centering vector and optional PCA matrix strictly on dev/background frames."""
        if not frame_sequences:
            raise ValueError("Cannot fit FeatureCalibrator on empty frame list")
        mat = np.concatenate([np.asarray(x, dtype=np.float64) for x in frame_sequences], axis=0)
        if mat.ndim != 2 or mat.shape[0] < 2 or not np.all(np.isfinite(mat)):
            raise ValueError(f"Invalid calibration matrix shape/values: {mat.shape}")

        mean = np.mean(mat, axis=0) if center else np.zeros(mat.shape[1], dtype=np.float64)
        centered = mat - mean[None, :]
        pca_mat: np.ndarray | None = None

        if pca_dim is not None:
            max_k = min(centered.shape[0] - 1, centered.shape[1])
            if pca_dim < 1 or pca_dim > max_k:
                raise ValueError(f"pca_dim must be in [1, {max_k}], got {pca_dim}")
            # Economy SVD avoids forming large [D, D] covariance unnecessarily.
            _, s_vals, vt = np.linalg.svd(centered, full_matrices=False)
            components = vt[:pca_dim].T  # [D, k]
            if whiten:
                var = (s_vals[:pca_dim] ** 2) / float(max(1, centered.shape[0] - 1))
                scale = 1.0 / np.sqrt(var + whiten_eps)
                components = components * scale[None, :]
            pca_mat = components.astype(np.float32)

        auto_tag = tag
        if auto_tag is None:
            parts: list[str] = ["centered" if center else "raw"]
            if pca_dim is not None:
                parts.append(f"pca{pca_dim}{'w' if whiten else ''}")
            auto_tag = "-".join(parts)

        return cls(
            mean=mean.astype(np.float32) if center else None,
            pca_matrix=pca_mat,
            normalize_frames=normalize_frames,
            tag=auto_tag,
        )

    def transform(self, features: np.ndarray) -> np.ndarray:
        """Apply calibration transform to [T, D] frame sequence."""
        arr = np.asarray(features, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] == 0 or not np.all(np.isfinite(arr)):
            raise ValueError(f"Expected non-empty finite 2D array, got shape {arr.shape}")
        if self.mean is not None:
            if arr.shape[1] != self.mean.shape[0]:
                raise ValueError(
                    f"Feature dim mismatch: got {arr.shape[1]}, expected {self.mean.shape[0]}"
                )
            arr = arr - self.mean[None, :]
        if self.pca_matrix is not None:
            if arr.shape[1] != self.pca_matrix.shape[0]:
                raise ValueError(
                    f"PCA input dim mismatch: got {arr.shape[1]}, "
                    f"expected {self.pca_matrix.shape[0]}"
                )
            arr = arr @ self.pca_matrix
        if self.normalize_frames:
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            arr = arr / np.maximum(norms, 1e-8)
        return arr.astype(np.float32)

    def save(self, path: Path | str) -> None:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, np.ndarray] = {
            "normalize_frames": np.array([int(self.normalize_frames)], dtype=np.int32),
            "tag": np.array([self.tag]),
        }
        if self.mean is not None:
            payload["mean"] = self.mean
        if self.pca_matrix is not None:
            payload["pca_matrix"] = self.pca_matrix
        np.savez(dest, **payload)

    @classmethod
    def load(cls, path: Path | str) -> FeatureCalibrator:
        with np.load(Path(path), allow_pickle=False) as arc:
            mean = arc["mean"].astype(np.float32) if "mean" in arc.files else None
            pca = arc["pca_matrix"].astype(np.float32) if "pca_matrix" in arc.files else None
            norm_flag = (
                bool(int(arc["normalize_frames"][0])) if "normalize_frames" in arc.files else True
            )
            tag = str(arc["tag"][0]) if "tag" in arc.files else "loaded"
        return cls(mean=mean, pca_matrix=pca, normalize_frames=norm_flag, tag=tag)
