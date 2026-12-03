"""Unit and integration tests for portable K-Means image segmentation."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import SegmentationConfig  # noqa: E402
from image_loader import (  # noqa: E402
    convert_from_rgb,
    convert_to_rgb,
    generate_sample_landscape,
    load_image_rgb,
    preprocess_image,
)
from kmeans import KMeansSegmenter  # noqa: E402
from main import parse_args, run_pipeline  # noqa: E402


class TestColorSpaceConversions(unittest.TestCase):
    """Verify RGB <-> HSV and RGB <-> LAB conversions are accurate inverses."""

    def test_roundtrip_all_supported_spaces(self) -> None:
        rng = np.random.default_rng(123)
        sample_rgb = rng.integers(0, 256, size=(20, 20, 3), dtype=np.uint8)
        # Include primary corners and grays
        corners = np.array(
            [
                [0, 0, 0],
                [255, 255, 255],
                [255, 0, 0],
                [0, 255, 0],
                [0, 0, 255],
                [255, 255, 0],
                [0, 255, 255],
                [255, 0, 255],
                [128, 128, 128],
            ],
            dtype=np.uint8,
        ).reshape(3, 3, 3)

        for img in (sample_rgb, corners):
            for space in ("RGB", "HSV", "LAB"):
                converted = convert_from_rgb(img, space)
                reconstructed = convert_to_rgb(converted, space)
                self.assertEqual(reconstructed.dtype, np.uint8)
                self.assertEqual(reconstructed.shape, img.shape)
                max_diff = int(
                    np.max(
                        np.abs(
                            reconstructed.astype(np.int16) - img.astype(np.int16)
                        )
                    )
                )
                self.assertLessEqual(
                    max_diff,
                    1,
                    f"Round-trip drift too large for {space}: max_diff={max_diff}",
                )


class TestKMeansSegmenter(unittest.TestCase):
    """Verify from-scratch K-Means behavior and edge cases."""

    def test_separates_well_defined_color_clusters(self) -> None:
        rng = np.random.default_rng(7)
        c1 = rng.normal([250, 10, 10], scale=2.0, size=(100, 3))
        c2 = rng.normal([10, 240, 15], scale=2.0, size=(100, 3))
        c3 = rng.normal([15, 20, 245], scale=2.0, size=(100, 3))
        pixels = np.vstack([c1, c2, c3])

        seg = KMeansSegmenter(k=3, max_iter=50, tol=1e-4, seed=42)
        result = seg.segment(pixels, image_shape=(15, 20, 3))

        self.assertTrue(result.converged)
        self.assertEqual(result.segmented_feature_image.shape, (15, 20, 3))
        self.assertEqual(len(np.unique(result.labels)), 3)
        # Each 100-pixel block should map consistently to one cluster
        self.assertEqual(len(np.unique(result.labels[:100])), 1)
        self.assertEqual(len(np.unique(result.labels[100:200])), 1)
        self.assertEqual(len(np.unique(result.labels[200:])), 1)

    def test_handles_fewer_unique_colors_than_k(self) -> None:
        # Solid single-color image with K=5 should not crash or emit NaNs
        pixels = np.full((64, 3), 120.0, dtype=np.float64)
        seg = KMeansSegmenter(k=5, max_iter=20, seed=0)
        result = seg.segment(pixels, image_shape=(8, 8, 3))

        self.assertFalse(np.isnan(result.centroids).any())
        self.assertEqual(result.segmented_feature_image.shape, (8, 8, 3))
        self.assertTrue(np.allclose(result.segmented_feature_image, 120.0))

    def test_chunked_distance_matches_single_batch(self) -> None:
        rng = np.random.default_rng(99)
        pixels = rng.uniform(0, 255, size=(500, 3))
        seg_small_chunk = KMeansSegmenter(k=4, seed=11, chunk_size=37)
        seg_large_chunk = KMeansSegmenter(k=4, seed=11, chunk_size=10000)

        res_a = seg_small_chunk.segment(pixels, (25, 20, 3))
        res_b = seg_large_chunk.segment(pixels, (25, 20, 3))

        np.testing.assert_array_equal(res_a.labels, res_b.labels)
        np.testing.assert_allclose(res_a.centroids, res_b.centroids)


class TestEndToEndPipeline(unittest.TestCase):
    """Verify full pipeline across color spaces and external working directories."""

    def test_pipeline_all_color_spaces_and_unicode_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            img_path = tmp_root / "ảnh mẫu phong cảnh.png"
            out_dir = tmp_root / "kết quả"
            generate_sample_landscape(img_path, width=160, height=120)

            loaded = load_image_rgb(img_path, backend="pil")
            self.assertEqual(loaded.shape, (120, 160, 3))

            for cs in ("RGB", "HSV", "LAB"):
                _, pixels_2d, shape = preprocess_image(
                    loaded, color_space=cs, max_size=80
                )
                self.assertEqual(shape[0], 60)
                self.assertEqual(shape[1], 80)
                self.assertEqual(pixels_2d.shape, (4800, 3))

                cfg = SegmentationConfig(
                    image_path=img_path,
                    k=4,
                    color_space=cs,
                    max_size=80,
                    output_dir=out_dir,
                    show_plot=False,
                    save_output=True,
                )
                comp_path = run_pipeline(cfg)
                self.assertIsNotNone(comp_path)
                assert comp_path is not None
                self.assertTrue(comp_path.exists())

    def test_cli_runs_from_external_working_directory(self) -> None:
        with tempfile.TemporaryDirectory() as external_cwd:
            out_dir = Path(external_cwd) / "out"
            cmd = [
                sys.executable,
                str(PROJECT_ROOT / "main.py"),
                "--clusters",
                "4",
                "--color-space",
                "lab",
                "--max-size",
                "96",
                "--output-dir",
                str(out_dir),
                "--no-show",
            ]
            completed = subprocess.run(
                cmd,
                cwd=external_cwd,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                completed.returncode,
                0,
                f"CLI failed from external cwd:\nSTDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}",
            )
            expected_comp = out_dir / "sample_landscape_k4_lab_comparison.png"
            expected_seg = out_dir / "sample_landscape_k4_lab_segmented.png"
            self.assertTrue(expected_comp.exists())
            self.assertTrue(expected_seg.exists())

    def test_parse_args_accepts_lowercase_choices(self) -> None:
        cfg = parse_args(["-k", "3", "-c", "hsv", "--backend", "PIL", "--no-show"])
        self.assertEqual(cfg.k, 3)
        self.assertEqual(cfg.color_space, "HSV")
        self.assertEqual(cfg.backend, "pil")
        self.assertFalse(cfg.show_plot)

    def test_visualizer_fallback_without_matplotlib(self) -> None:
        from visualizer import visualize_results

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            orig = np.full((24, 32, 3), 80, dtype=np.uint8)
            seg = np.full((24, 32, 3), 200, dtype=np.uint8)
            with mock.patch.dict(
                sys.modules, {"matplotlib": None, "matplotlib.pyplot": None}
            ):
                comp_path, seg_path = visualize_results(
                    original_rgb=orig,
                    segmented_rgb=seg,
                    k=3,
                    color_space="RGB",
                    n_iter=5,
                    output_dir=out_dir,
                    image_stem="fallback_test",
                    show_plot=False,
                    save_output=True,
                )
            self.assertIsNotNone(comp_path)
            self.assertIsNotNone(seg_path)
            assert comp_path is not None and seg_path is not None
            self.assertTrue(comp_path.exists())
            self.assertTrue(seg_path.exists())

    def test_portable_copied_project_without_assets_runs_out_of_box(self) -> None:
        """Simulate copying only .py files to another machine without assets/."""
        with tempfile.TemporaryDirectory() as remote_dir:
            remote_root = Path(remote_dir) / "copied_lab3"
            remote_root.mkdir()
            for py_name in (
                "config.py",
                "image_loader.py",
                "kmeans.py",
                "visualizer.py",
                "main.py",
            ):
                shutil.copy2(PROJECT_ROOT / py_name, remote_root / py_name)

            completed = subprocess.run(
                [sys.executable, str(remote_root / "main.py"), "--no-show"],
                cwd=remote_dir,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                completed.returncode,
                0,
                f"Portable copy failed:\nSTDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}",
            )
            self.assertTrue((remote_root / "assets" / "sample_landscape.png").exists())
            self.assertTrue(
                (
                    remote_root
                    / "outputs"
                    / "sample_landscape_k5_rgb_comparison.png"
                ).exists()
            )

    def test_missing_custom_image_returns_clean_error(self) -> None:
        completed = subprocess.run(
            [
                sys.executable,
                str(PROJECT_ROOT / "main.py"),
                "--image",
                "non_existent_photo.jpg",
                "--no-show",
            ],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("[Error]", completed.stderr)


if __name__ == "__main__":
    unittest.main()
