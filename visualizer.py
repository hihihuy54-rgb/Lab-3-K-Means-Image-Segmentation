"""Step 5: Portable visualization and saving of original vs segmented images."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np


def _is_headless_environment() -> bool:
    """Detect whether the current environment lacks a GUI display server."""
    if sys.platform.startswith("linux"):
        has_display = bool(
            os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
        )
        # Allow notebook environments (Colab / Jupyter) to keep inline backends
        in_notebook = "ipykernel" in sys.modules or "COLAB_RELEASE_TAG" in os.environ
        return not has_display and not in_notebook
    return False


def _save_rgb_image(rgb: np.ndarray, output_path: Path) -> None:
    """Save a uint8 RGB array using Pillow, OpenCV, or Matplotlib fallback."""
    try:
        from PIL import Image

        Image.fromarray(rgb).save(output_path)
    except ImportError:
        try:
            import cv2

            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            ok, encoded = cv2.imencode(output_path.suffix or ".png", bgr)
            if not ok:
                raise RuntimeError(f"OpenCV failed to encode {output_path}")
            encoded.tofile(str(output_path))
        except ImportError:
            import matplotlib.image as mpimg

            mpimg.imsave(output_path, rgb)


def _save_without_matplotlib(
    original_rgb: np.ndarray,
    segmented_rgb: np.ndarray,
    comparison_path: Path,
    segmented_path: Path,
) -> None:
    """Fallback image saver when Matplotlib is unavailable."""
    _save_rgb_image(segmented_rgb, segmented_path)

    h, w, _ = original_rgb.shape
    gap = 16
    combined = np.full((h, w * 2 + gap, 3), 255, dtype=np.uint8)
    combined[:, :w] = original_rgb
    combined[:, w + gap :] = segmented_rgb
    _save_rgb_image(combined, comparison_path)


def visualize_results(
    original_rgb: np.ndarray,
    segmented_rgb: np.ndarray,
    k: int,
    color_space: str,
    n_iter: int,
    output_dir: Path,
    image_stem: str = "image",
    show_plot: bool = True,
    save_output: bool = True,
) -> Tuple[Optional[Path], Optional[Path]]:
    """Display original and segmented images side-by-side and optionally save files.

    Works across desktop GUIs, Jupyter/Colab notebooks, and headless terminals.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    cs_lower = color_space.lower()
    comparison_path = output_dir / f"{image_stem}_k{k}_{cs_lower}_comparison.png"
    segmented_path = output_dir / f"{image_stem}_k{k}_{cs_lower}_segmented.png"

    try:
        import matplotlib

        use_headless = (not show_plot) or _is_headless_environment()
        if use_headless and "matplotlib.pyplot" not in sys.modules:
            matplotlib.use("Agg")

        try:
            import matplotlib.pyplot as plt
        except Exception:
            matplotlib.use("Agg", force=True)
            import matplotlib.pyplot as plt
            use_headless = True
    except ImportError:
        if save_output:
            _save_without_matplotlib(
                original_rgb, segmented_rgb, comparison_path, segmented_path
            )
            return comparison_path, segmented_path
        return None, None

    if save_output:
        _save_rgb_image(segmented_rgb, segmented_path)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    axes[0].imshow(original_rgb)
    axes[0].set_title(
        f"Original Image ({original_rgb.shape[1]}x{original_rgb.shape[0]})",
        fontsize=12,
        fontweight="bold",
    )
    axes[0].axis("off")

    axes[1].imshow(segmented_rgb)
    axes[1].set_title(
        f"K-Means Segmented (K={k}, {color_space}, {n_iter} iters)",
        fontsize=12,
        fontweight="bold",
    )
    axes[1].axis("off")

    fig.suptitle(
        "K-Means Image Segmentation (From Scratch)",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()

    saved_comparison: Optional[Path] = None
    saved_segmented: Optional[Path] = segmented_path if save_output else None

    if save_output:
        fig.savefig(comparison_path, dpi=150, bbox_inches="tight")
        saved_comparison = comparison_path

    if show_plot and not use_headless:
        try:
            plt.show()
        except Exception as exc:
            print(f"[Info] GUI display unavailable ({exc}); output saved to disk.")
    plt.close(fig)

    return saved_comparison, saved_segmented
