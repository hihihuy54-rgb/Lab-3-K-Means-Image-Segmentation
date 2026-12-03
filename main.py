"""Main entry point for Practice Exercise 3: K-Means Image Segmentation.

Runs all 5 required steps cleanly on any operating system and Python environment:
1. Load the image (PIL or OpenCV) and convert color space (RGB, HSV, or LAB).
2. Preprocess: resize for speed and flatten into a 2D pixel feature array.
3. Apply from-scratch K-Means clustering (Euclidean distance & mean updates).
4. Segment the image by replacing pixels with centroid colors and reshaping.
5. Visualize original vs segmented images side-by-side and save outputs.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _check_dependencies() -> None:
    """Verify minimum runtime packages and give an actionable message if missing."""
    missing = []
    if importlib.util.find_spec("numpy") is None:
        missing.append("numpy")
    has_pil = importlib.util.find_spec("PIL") is not None
    has_cv2 = importlib.util.find_spec("cv2") is not None
    if not has_pil and not has_cv2:
        missing.append("pillow")

    if missing:
        req_file = PROJECT_ROOT / "requirements.txt"
        raise ImportError(
            f"Missing required Python packages: {', '.join(missing)}.\n"
            f"Please install dependencies first:\n"
            f"  pip install -r \"{req_file}\""
        )


_check_dependencies()

from config import (  # noqa: E402
    DEFAULT_IMAGE_PATH,
    OUTPUTS_DIR,
    SUPPORTED_BACKENDS,
    SUPPORTED_COLOR_SPACES,
    SegmentationConfig,
)
from image_loader import (  # noqa: E402
    convert_to_rgb,
    generate_sample_landscape,
    load_image_rgb,
    preprocess_image,
)
from kmeans import KMeansSegmenter  # noqa: E402
from visualizer import visualize_results  # noqa: E402


def _configure_console_encoding() -> None:
    """Avoid UnicodeEncodeError on Windows terminals with legacy code pages."""
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def parse_args(argv: Optional[Sequence[str]] = None) -> SegmentationConfig:
    """Parse command-line options into a validated SegmentationConfig."""
    parser = argparse.ArgumentParser(
        description="K-Means Image Segmentation from scratch (Practice Exercise 3)."
    )
    parser.add_argument(
        "-i",
        "--image",
        type=Path,
        default=DEFAULT_IMAGE_PATH,
        help="Path to input image. Defaults to bundled assets/sample_landscape.png.",
    )
    parser.add_argument(
        "-k",
        "--clusters",
        type=int,
        default=5,
        help="Number of color clusters K (default: 5).",
    )
    parser.add_argument(
        "-c",
        "--color-space",
        type=str.upper,
        default="RGB",
        choices=SUPPORTED_COLOR_SPACES,
        help="Color space for clustering: RGB, HSV, or LAB (default: RGB).",
    )
    parser.add_argument(
        "-s",
        "--max-size",
        type=int,
        default=256,
        help="Maximum width/height after resizing for speed (default: 256).",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=100,
        help="Maximum K-Means iterations (default: 100).",
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=1e-4,
        help="Centroid shift convergence tolerance (default: 1e-4).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible centroid initialization (default: 42).",
    )
    parser.add_argument(
        "--backend",
        type=str.lower,
        default="auto",
        choices=SUPPORTED_BACKENDS,
        help="Image reading backend: auto, pil, or cv2 (default: auto).",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=OUTPUTS_DIR,
        help="Directory to save output images (default: ./outputs).",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save result images without opening a GUI plot window.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not write output files to disk.",
    )

    args = parser.parse_args(argv)
    config = SegmentationConfig(
        image_path=args.image,
        k=args.clusters,
        color_space=args.color_space,
        max_size=args.max_size,
        max_iter=args.max_iter,
        tol=args.tol,
        seed=args.seed,
        backend=args.backend,
        output_dir=args.output_dir,
        show_plot=not args.no_show,
        save_output=not args.no_save,
    )
    config.validate()
    return config


def run_pipeline(config: SegmentationConfig) -> Path | None:
    """Execute the complete 5-step K-Means segmentation pipeline."""
    config.validate()
    start_time = time.perf_counter()

    # Ensure default bundled sample image exists even if assets/ was emptied
    image_path = config.image_path
    if not image_path.exists() and image_path.resolve() == DEFAULT_IMAGE_PATH.resolve():
        print(f"[Setup] Generating default sample image at: {image_path}")
        generate_sample_landscape(image_path)

    # Step 1: Load image
    print(f"[Step 1] Loading image: {image_path} (backend={config.backend})")
    raw_rgb = load_image_rgb(image_path, backend=config.backend)
    print(f"         Original resolution: {raw_rgb.shape[1]}x{raw_rgb.shape[0]}")

    # Step 2: Preprocess (resize, convert color space, flatten to 2D)
    print(
        f"[Step 2] Resizing (max_size={config.max_size}) and converting to "
        f"{config.color_space}..."
    )
    resized_rgb, pixels_2d, image_shape = preprocess_image(
        raw_rgb, color_space=config.color_space, max_size=config.max_size
    )
    print(
        f"         Preprocessed shape: {image_shape}, "
        f"Flattened 2D array: {pixels_2d.shape}"
    )

    # Step 3 & Step 4: K-Means clustering and image segmentation
    print(
        f"[Step 3] Running K-Means from scratch (K={config.k}, "
        f"max_iter={config.max_iter}, tol={config.tol})..."
    )
    segmenter = KMeansSegmenter(
        k=config.k,
        max_iter=config.max_iter,
        tol=config.tol,
        seed=config.seed,
    )
    result = segmenter.segment(pixels_2d, image_shape=image_shape)
    print(
        f"         Converged={result.converged} in {result.n_iter} iterations "
        f"(inertia={result.inertia:.2f})"
    )

    print("[Step 4] Reconstructing segmented RGB image...")
    segmented_rgb = convert_to_rgb(
        result.segmented_feature_image, color_space=config.color_space
    )

    # Step 5: Visualize and save results
    print("[Step 5] Visualizing original vs segmented image side-by-side...")
    comparison_path, segmented_path = visualize_results(
        original_rgb=resized_rgb,
        segmented_rgb=segmented_rgb,
        k=config.k,
        color_space=config.color_space,
        n_iter=result.n_iter,
        output_dir=config.output_dir,
        image_stem=image_path.stem,
        show_plot=config.show_plot,
        save_output=config.save_output,
    )

    elapsed = time.perf_counter() - start_time
    print(f"[Done] Completed in {elapsed:.2f}s.")
    if comparison_path is not None:
        print(f"       Comparison saved to: {comparison_path}")
    if segmented_path is not None:
        print(f"       Segmented saved to:  {segmented_path}")

    return comparison_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    _configure_console_encoding()
    try:
        config = parse_args(argv)
        run_pipeline(config)
        return 0
    except Exception as exc:
        print(f"[Error] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
