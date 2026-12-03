"""Step 1 & Step 2: Portable image loading, color conversion, resizing, and flattening.

Supports both PIL (Pillow) and OpenCV (cv2) for reading images, and implements
exact vectorized RGB <-> HSV and RGB <-> CIE LAB conversions in NumPy so that all
color spaces work on any device without requiring OpenCV or scikit-image.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np

# D65 standard illuminant white point and CIE LAB threshold constants
_D65_WHITE = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)
_LAB_DELTA = 6.0 / 29.0
_LAB_DELTA_CUBED = _LAB_DELTA ** 3
_LAB_FACTOR = 1.0 / (3.0 * (_LAB_DELTA ** 2))
_LAB_OFFSET = 4.0 / 29.0

_SRGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)

_XYZ_TO_SRGB = np.array(
    [
        [3.2404542, -1.5371385, -0.4985314],
        [-0.9692660, 1.8760108, 0.0415560],
        [0.0556434, -0.2040259, 1.0572252],
    ],
    dtype=np.float64,
)


def _load_with_pil(image_path: Path) -> np.ndarray:
    """Load an image as an RGB uint8 NumPy array using Pillow."""
    from PIL import Image, ImageOps

    with Image.open(image_path) as img:
        # Respect EXIF orientation on smartphone photos across devices
        oriented = ImageOps.exif_transpose(img)
        rgb_img = oriented.convert("RGB")
        return np.asarray(rgb_img, dtype=np.uint8)


def _load_with_cv2(image_path: Path) -> np.ndarray:
    """Load an image as an RGB uint8 NumPy array using OpenCV.

    Uses np.fromfile + cv2.imdecode so non-ASCII/Unicode file paths on Windows
    also load reliably.
    """
    import cv2

    raw_bytes = np.fromfile(str(image_path), dtype=np.uint8)
    bgr_img = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    if bgr_img is None:
        raise ValueError(f"OpenCV failed to decode image: {image_path}")
    return cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)


def load_image_rgb(image_path: Path | str, backend: str = "auto") -> np.ndarray:
    """Read an image from disk as an (H, W, 3) uint8 RGB array.

    Args:
        image_path: Path to the image file.
        backend: 'auto', 'pil', or 'cv2'. In 'auto' mode, Pillow is tried first
            and OpenCV is used as fallback if Pillow is unavailable.

    Returns:
        RGB image array with dtype uint8 and shape (H, W, 3).
    """
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")

    backend_norm = backend.lower()
    if backend_norm == "pil":
        try:
            return _load_with_pil(path)
        except ImportError as exc:
            raise ImportError(
                "Requested backend 'pil' requires Pillow (pip install pillow)."
            ) from exc
    if backend_norm == "cv2":
        try:
            return _load_with_cv2(path)
        except ImportError as exc:
            raise ImportError(
                "Requested backend 'cv2' requires OpenCV (pip install opencv-python)."
            ) from exc
    if backend_norm != "auto":
        raise ValueError(f"Unknown backend '{backend}'. Use 'auto', 'pil', or 'cv2'.")

    try:
        return _load_with_pil(path)
    except ImportError:
        try:
            return _load_with_cv2(path)
        except ImportError as exc:
            raise ImportError(
                "Neither Pillow nor OpenCV (cv2) is installed. "
                "Install dependencies with: pip install -r requirements.txt"
            ) from exc


def resize_image(rgb_image: np.ndarray, max_size: int = 256) -> np.ndarray:
    """Resize an image so its longest side is at most max_size, keeping aspect ratio."""
    height, width = rgb_image.shape[:2]
    longest_side = max(height, width)
    if longest_side <= max_size:
        return rgb_image.copy()

    scale = max_size / float(longest_side)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))

    try:
        from PIL import Image

        resampling = (
            Image.Resampling.LANCZOS
            if hasattr(Image, "Resampling")
            else Image.LANCZOS
        )
        resized = Image.fromarray(rgb_image).resize(
            (new_width, new_height), resample=resampling
        )
        return np.asarray(resized, dtype=np.uint8)
    except ImportError:
        try:
            import cv2

            return cv2.resize(
                rgb_image, (new_width, new_height), interpolation=cv2.INTER_AREA
            )
        except ImportError:
            # Pure NumPy nearest-neighbor fallback if neither PIL nor cv2 is present
            y_idx = np.linspace(0, height - 1, new_height).round().astype(int)
            x_idx = np.linspace(0, width - 1, new_width).round().astype(int)
            return rgb_image[np.ix_(y_idx, x_idx)].copy()


def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """Convert RGB [0, 255] array to normalized HSV [0, 1] float64 array."""
    rgb_norm = np.asarray(rgb, dtype=np.float64) / 255.0
    r, g, b = rgb_norm[..., 0], rgb_norm[..., 1], rgb_norm[..., 2]

    cmax = np.max(rgb_norm, axis=-1)
    cmin = np.min(rgb_norm, axis=-1)
    delta = cmax - cmin

    h = np.zeros_like(cmax)
    nonzero_delta = delta > 1e-12

    r_mask = nonzero_delta & (cmax == r)
    g_mask = nonzero_delta & (cmax == g) & ~r_mask
    b_mask = nonzero_delta & ~r_mask & ~g_mask

    h[r_mask] = np.mod((g[r_mask] - b[r_mask]) / delta[r_mask], 6.0)
    h[g_mask] = ((b[g_mask] - r[g_mask]) / delta[g_mask]) + 2.0
    h[b_mask] = ((r[b_mask] - g[b_mask]) / delta[b_mask]) + 4.0
    h = np.mod(h / 6.0, 1.0)

    s = np.where(cmax > 1e-12, delta / np.where(cmax > 1e-12, cmax, 1.0), 0.0)
    v = cmax
    return np.stack([h, s, v], axis=-1)


def hsv_to_rgb(hsv: np.ndarray) -> np.ndarray:
    """Convert HSV [0, 1] float array back to RGB uint8 [0, 255] array."""
    hsv_arr = np.asarray(hsv, dtype=np.float64)
    h = np.mod(hsv_arr[..., 0], 1.0) * 6.0
    s = np.clip(hsv_arr[..., 1], 0.0, 1.0)
    v = np.clip(hsv_arr[..., 2], 0.0, 1.0)

    i = np.floor(h).astype(np.int64) % 6
    f = h - np.floor(h)
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)

    r = np.empty_like(v)
    g = np.empty_like(v)
    b = np.empty_like(v)

    for sector, (rc, gc, bc) in enumerate(
        [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)]
    ):
        mask = i == sector
        r[mask] = rc[mask]
        g[mask] = gc[mask]
        b[mask] = bc[mask]

    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB [0, 255] array to CIE L*a*b* (D65) float64 array."""
    srgb = np.asarray(rgb, dtype=np.float64) / 255.0
    linear = np.where(
        srgb <= 0.04045,
        srgb / 12.92,
        np.power((srgb + 0.055) / 1.055, 2.4),
    )

    xyz = linear @ _SRGB_TO_XYZ.T
    xyz_scaled = xyz / _D65_WHITE

    f_xyz = np.where(
        xyz_scaled > _LAB_DELTA_CUBED,
        np.cbrt(np.maximum(xyz_scaled, 0.0)),
        _LAB_FACTOR * xyz_scaled + _LAB_OFFSET,
    )

    fx, fy, fz = f_xyz[..., 0], f_xyz[..., 1], f_xyz[..., 2]
    l_chan = 116.0 * fy - 16.0
    a_chan = 500.0 * (fx - fy)
    b_chan = 200.0 * (fy - fz)
    return np.stack([l_chan, a_chan, b_chan], axis=-1)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """Convert CIE L*a*b* (D65) array back to sRGB uint8 [0, 255] array."""
    lab_arr = np.asarray(lab, dtype=np.float64)
    l_chan, a_chan, b_chan = lab_arr[..., 0], lab_arr[..., 1], lab_arr[..., 2]

    fy = (l_chan + 16.0) / 116.0
    fx = (a_chan / 500.0) + fy
    fz = fy - (b_chan / 200.0)
    f_xyz = np.stack([fx, fy, fz], axis=-1)

    xyz_scaled = np.where(
        f_xyz > _LAB_DELTA,
        np.power(f_xyz, 3),
        (f_xyz - _LAB_OFFSET) / _LAB_FACTOR,
    )
    xyz = xyz_scaled * _D65_WHITE
    linear = xyz @ _XYZ_TO_SRGB.T
    linear = np.clip(linear, 0.0, 1.0)

    srgb = np.where(
        linear <= 0.0031308,
        12.92 * linear,
        1.055 * np.power(linear, 1.0 / 2.4) - 0.055,
    )
    return np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)


def convert_from_rgb(rgb_image: np.ndarray, color_space: str) -> np.ndarray:
    """Convert an RGB uint8 image into the target feature color space (float64)."""
    cs = color_space.upper()
    if cs == "RGB":
        return rgb_image.astype(np.float64)
    if cs == "HSV":
        return rgb_to_hsv(rgb_image)
    if cs == "LAB":
        return rgb_to_lab(rgb_image)
    raise ValueError(f"Unsupported color space: {color_space}")


def convert_to_rgb(feature_image: np.ndarray, color_space: str) -> np.ndarray:
    """Convert an image from the clustering color space back to uint8 RGB."""
    cs = color_space.upper()
    if cs == "RGB":
        return np.clip(np.round(feature_image), 0, 255).astype(np.uint8)
    if cs == "HSV":
        return hsv_to_rgb(feature_image)
    if cs == "LAB":
        return lab_to_rgb(feature_image)
    raise ValueError(f"Unsupported color space: {color_space}")


def preprocess_image(
    rgb_image: np.ndarray,
    color_space: str = "RGB",
    max_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int, int]]:
    """Resize an RGB image, convert color space, and flatten into 2D pixel array.

    Returns:
        resized_rgb: The resized original RGB image (H, W, 3), uint8.
        pixels_2d: Flattened 2D feature matrix of shape (H * W, 3), float64.
        image_shape: Target (H, W, 3) shape used to reconstruct the image.
    """
    resized_rgb = resize_image(rgb_image, max_size=max_size)
    converted = convert_from_rgb(resized_rgb, color_space=color_space)
    image_shape = converted.shape
    pixels_2d = converted.reshape(-1, image_shape[2]).astype(np.float64)
    return resized_rgb, pixels_2d, (int(image_shape[0]), int(image_shape[1]), int(image_shape[2]))


def generate_sample_landscape(output_path: Path, width: int = 640, height: int = 420) -> Path:
    """Generate a natural-looking landscape PNG (sky, sun, mountains, lake, trees).

    Ensures the exercise always has a ready-to-run image on any machine even if
    no custom image is supplied or the sample file was removed.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    y, x = np.meshgrid(
        np.linspace(0.0, 1.0, height),
        np.linspace(0.0, 1.0, width),
        indexing="ij",
    )

    canvas = np.zeros((height, width, 3), dtype=np.float64)

    # Sky gradient (warm sunset horizon to deep blue zenith)
    horizon_y = 0.58
    sky_t = np.clip(y / horizon_y, 0.0, 1.0)
    sky_top = np.array([35.0, 95.0, 175.0])
    sky_bottom = np.array([250.0, 185.0, 115.0])
    sky = sky_top * (1.0 - sky_t[..., None]) + sky_bottom * sky_t[..., None]
    canvas[:] = sky

    # Sun with soft glow
    sun_x, sun_y = 0.72, 0.24
    dist_sun = np.sqrt(((x - sun_x) * (width / height)) ** 2 + (y - sun_y) ** 2)
    sun_glow = np.exp(-((dist_sun / 0.14) ** 2))
    canvas += sun_glow[..., None] * np.array([95.0, 70.0, 20.0])
    sun_disc = dist_sun < 0.065
    canvas[sun_disc] = np.array([255.0, 238.0, 165.0])

    # Distant and near mountain ridges
    far_ridge = 0.44 + 0.09 * np.sin(x * 9.5 + 0.5) + 0.04 * np.cos(x * 21.0)
    near_ridge = 0.50 + 0.08 * np.sin(x * 7.0 + 2.3) + 0.03 * np.sin(x * 17.0)
    far_mask = (y >= far_ridge) & (y < horizon_y)
    near_mask = (y >= near_ridge) & (y < horizon_y)
    canvas[far_mask] = np.array([86.0, 102.0, 138.0])
    canvas[near_mask] = np.array([52.0, 74.0, 92.0])

    # Lake reflection below horizon
    lake_mask = y >= horizon_y
    lake_t = np.clip((y - horizon_y) / (1.0 - horizon_y), 0.0, 1.0)
    water_top = np.array([62.0, 125.0, 168.0])
    water_bottom = np.array([24.0, 68.0, 108.0])
    water = water_top * (1.0 - lake_t[..., None]) + water_bottom * lake_t[..., None]
    ripple = 8.0 * np.sin(y * 150.0 + x * 18.0)
    water = water + ripple[..., None]
    canvas[lake_mask] = water[lake_mask]

    # Sun reflection column on water
    refl_mask = (y >= horizon_y) & (np.abs(x - sun_x) < (0.04 + 0.05 * lake_t))
    ripple_bright = (np.sin(y * 190.0) > 0.1) & refl_mask
    canvas[ripple_bright] = np.array([248.0, 212.0, 140.0])

    # Foreground grassy hills on left and right
    left_hill = 0.72 + 0.14 * np.clip((x - 0.1) * 1.4, 0.0, 1.0) - 0.03 * np.sin(x * 12.0)
    right_hill = 0.78 + 0.12 * np.clip((0.9 - x) * 1.6, 0.0, 1.0)
    grass_mask = (y >= left_hill) | (y >= right_hill)
    grass_shade = np.clip(0.85 + 0.25 * np.sin(x * 40.0) * np.cos(y * 35.0), 0.65, 1.15)
    grass_color = np.array([46.0, 122.0, 58.0]) * grass_shade[..., None]
    canvas[grass_mask] = grass_color[grass_mask]

    # Simple pine tree silhouettes on left hill
    for tx, ty, th, tw in [(0.10, 0.75, 0.18, 0.045), (0.17, 0.78, 0.15, 0.038), (0.24, 0.81, 0.12, 0.032)]:
        in_y = (y >= ty - th) & (y <= ty)
        rel_h = np.clip((y - (ty - th)) / th, 0.0, 1.0)
        tree_mask = in_y & (np.abs(x - tx) <= (tw * rel_h))
        canvas[tree_mask] = np.array([25.0, 72.0, 38.0])

    img_uint8 = np.clip(np.round(canvas), 0, 255).astype(np.uint8)
    try:
        from PIL import Image

        Image.fromarray(img_uint8).save(output_path)
    except ImportError:
        import cv2

        bgr = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2BGR)
        ok, encoded = cv2.imencode(output_path.suffix or ".png", bgr)
        if not ok:
            raise RuntimeError(f"Failed to encode sample image to {output_path}")
        encoded.tofile(str(output_path))
    return output_path
