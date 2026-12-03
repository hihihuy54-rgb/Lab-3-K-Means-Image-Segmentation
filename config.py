"""Central configuration and portable path resolution for K-Means segmentation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# Always resolve paths relative to this project directory so the project runs
# regardless of the caller's current working directory or operating system.
PROJECT_DIR: Path = Path(__file__).resolve().parent
ASSETS_DIR: Path = PROJECT_DIR / "assets"
OUTPUTS_DIR: Path = PROJECT_DIR / "outputs"
DEFAULT_IMAGE_PATH: Path = ASSETS_DIR / "sample_landscape.png"

SUPPORTED_COLOR_SPACES = ("RGB", "HSV", "LAB")
SUPPORTED_BACKENDS = ("auto", "pil", "cv2")


@dataclass
class SegmentationConfig:
    """Configuration parameters for the K-Means image segmentation pipeline."""

    image_path: Path = DEFAULT_IMAGE_PATH
    k: int = 5
    color_space: str = "RGB"
    max_size: int = 256
    max_iter: int = 100
    tol: float = 1e-4
    seed: Optional[int] = 42
    backend: str = "auto"
    output_dir: Path = OUTPUTS_DIR
    show_plot: bool = True
    save_output: bool = True

    def validate(self) -> None:
        """Validate configuration parameters before running the pipeline."""
        if self.k < 1:
            raise ValueError(f"k must be >= 1, got {self.k}.")
        if self.max_size < 8:
            raise ValueError(f"max_size must be >= 8, got {self.max_size}.")
        if self.max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {self.max_iter}.")
        if self.tol < 0:
            raise ValueError(f"tol must be >= 0, got {self.tol}.")

        normalized_cs = self.color_space.upper()
        if normalized_cs not in SUPPORTED_COLOR_SPACES:
            raise ValueError(
                f"Unsupported color_space '{self.color_space}'. "
                f"Choose one of {SUPPORTED_COLOR_SPACES}."
            )
        self.color_space = normalized_cs

        normalized_backend = self.backend.lower()
        if normalized_backend not in SUPPORTED_BACKENDS:
            raise ValueError(
                f"Unsupported backend '{self.backend}'. "
                f"Choose one of {SUPPORTED_BACKENDS}."
            )
        self.backend = normalized_backend
