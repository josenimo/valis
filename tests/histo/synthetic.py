"""Small synthetic slides that VALIS can register: textured, lobed tissue blobs on a background."""

from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import gaussian_filter, map_coordinates

SIZE = 512
SHIFT_XY = (23, 17)  # x, y of the H&E crop in the grey crop's frame


def _tissue(size, centre, seed=0):
    """Texture in [0, 1] inside a lobed blob, 0 outside; VALIS masks out background, so it needs tissue."""
    rng = np.random.default_rng(seed)
    field = gaussian_filter(rng.random((size, size)), 3) + gaussian_filter(rng.random((size, size)), 10)
    field = (field - field.min()) / np.ptp(field)
    yy, xx = np.mgrid[:size, :size] - float(centre)
    theta = np.arctan2(yy, xx)
    return field * (np.hypot(yy, xx) < 160 + 40 * np.sin(3 * theta) + 25 * np.cos(5 * theta))


def write_pair(dst: Path, shift_xy=SHIFT_XY) -> tuple[Path, Path]:
    """Grey IF `if.tif` and RGB H&E `he.tif`: 512 px crops of one field, the H&E crop offset by shift_xy."""
    dst.mkdir(parents=True, exist_ok=True)
    field = _tissue(600, centre=290)
    sx, sy = shift_xy
    grey = (field[:SIZE, :SIZE] * 255).astype(np.uint8)
    crop = field[sy : sy + SIZE, sx : sx + SIZE]
    rgb = (255 - crop[..., None] * np.array([60, 140, 90])).astype(np.uint8)
    if_f, he_f = dst / "if.tif", dst / "he.tif"
    tifffile.imwrite(if_f, grey)
    tifffile.imwrite(he_f, rgb, photometric="rgb")
    return if_f, he_f


def _smooth_warp(img, seed, amplitude=6.0, sigma=48):
    """Warp img by a smooth random displacement field of at most `amplitude` px."""
    rng = np.random.default_rng(seed)
    dy, dx = (gaussian_filter(rng.standard_normal(img.shape), sigma) for _ in range(2))
    scale = amplitude / max(np.abs(dy).max(), np.abs(dx).max())
    yy, xx = np.mgrid[: img.shape[0], : img.shape[1]].astype(float)
    return map_coordinates(img, [yy + scale * dy, xx + scale * dx], order=1, mode="constant")


def write_grey_trio(dst: Path) -> list[Path]:
    """Three grey 512 px slides, each a different smooth (non-rigid) warp of one field."""
    dst.mkdir(parents=True, exist_ok=True)
    field = _tissue(SIZE, centre=SIZE // 2)
    paths = []
    for i in range(3):
        f = dst / f"slide_{i}.tif"
        tifffile.imwrite(f, (_smooth_warp(field, seed=10 + i) * 255).astype(np.uint8))
        paths.append(f)
    return paths
