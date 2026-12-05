"""contrast -> blur -> tilt (CONTRACTS C5). size_px is applied by render()."""

import numpy as np
import numpy.typing as npt
from PIL import Image as PILImage
from scipy.ndimage import gaussian_filter

from acuity.core.types import Geometry, Image, Knobs


def tilt_homography(width: int, height: int, tilt_deg: float) -> npt.NDArray[np.float64]:
    """Plane rotated about the central vertical axis, pinhole focal length = width."""
    theta = np.deg2rad(tilt_deg)
    cx, cy = width / 2.0, height / 2.0
    rotate = np.array(
        [[np.cos(theta), 0.0, 0.0], [0.0, 1.0, 0.0], [np.sin(theta) / width, 0.0, 1.0]]
    )
    centre = np.array([[1.0, 0.0, cx], [0.0, 1.0, cy], [0.0, 0.0, 1.0]])
    uncentre = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]])
    result = centre @ rotate @ uncentre
    return np.asarray(result / result[2, 2], dtype=np.float64)


def apply(
    image: Image,
    geometry: Geometry,
    knobs: Knobs,
    *,
    background: tuple[int, int, int],
) -> tuple[Image, Geometry]:
    bg = np.array(background, dtype=np.float32)
    out = bg + np.float32(knobs.contrast) * (image.astype(np.float32) - bg)
    if knobs.blur_sigma > 0:
        for c in range(3):
            out[..., c] = gaussian_filter(out[..., c], sigma=knobs.blur_sigma, mode="nearest")
    if knobs.tilt_deg > 0:
        height, width = image.shape[:2]
        H = tilt_homography(width, height, knobs.tilt_deg)
        inverse = np.linalg.inv(H)  # PIL wants output -> input
        coefficients = tuple(float(v) for v in (inverse / inverse[2, 2]).ravel()[:8])
        for c in range(3):
            warped = PILImage.fromarray(np.ascontiguousarray(out[..., c])).transform(
                (width, height),
                PILImage.Transform.PERSPECTIVE,
                coefficients,
                PILImage.Resampling.BICUBIC,
                fillcolor=float(background[c]),
            )
            out[..., c] = np.asarray(warped, dtype=np.float32)
        geometry = geometry.transformed(H, width, height)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8), geometry
