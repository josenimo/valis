"""Additions for registering H&E against fluorescence, from Levente Temesvári-Nagy's valis_fixes.py and images.py.

given_rigid(...)    make the rigid step reproduce a given transformation, from matches made with it
bilinear_points()   during point-map export: sample the displacement field bilinearly instead of fitting a spline
hematoxylin(...)    hematoxylin optical density with one fixed stain matrix, independent of the other pixels
Hematoxylin         H&E processor built on hematoxylin(), instead of HEDeconvolution's per-tile Macenko fit
"""
import contextlib

import numpy as np
from scipy.ndimage import map_coordinates

from . import preprocessing, registration, warp_tools

# Captured at import: repeat given_rigid calls wrap this, so they replace each other instead of nesting
_upstream_rigid_register_partial = registration.Valis.rigid_register_partial


def given_rigid(px_to_um, size_px, fixed_um_to_other_um, fixed, other):
    """Patch Valis.rigid_register_partial so the rigid step reproduces a given transformation.

    px_to_um[name]: 3 x 3, full-resolution pixel of the file VALIS reads -> µm of that image (crop offset included).
    size_px[name]: (width, height) of that file at full resolution.
    VALIS image names are '<number>_<name>'. The feature matches are replaced by a 20 x 20 grid of points on the moving
    image and their positions under the given transformation, so VALIS' own fit returns that transformation.
    VALIS rounds the width and height of its small images separately, so each axis gets its own scale: one scale from the
    width alone put a 0.12-0.22 % y-scale error into the rigid map (Orion CRC10 rotated copy: rigid 4.9 -> 9-10 µm).
    A later call replaces the patch of an earlier one."""
    original = _upstream_rigid_register_partial
    to_fixed_um = {fixed: np.eye(3), other: np.linalg.inv(fixed_um_to_other_um)}

    def rigid_register_partial(self, tform_dict=None):
        rigid = original(self, tform_dict)
        rigid.transformer = self.rigid_reg_kwargs["transformer"]

        def processed_to_um(image):  # pixel of the small image VALIS registers on -> µm
            name = image.name.split("_", 1)[1]
            width, height = size_px[name]
            return px_to_um[name] @ np.diag([width / image.image.shape[1], height / image.image.shape[0], 1]), name

        for moving_index, fixed_index in rigid.iter_order:
            moving, target = rigid.img_obj_list[moving_index], rigid.img_obj_list[fixed_index]
            (m_to_um, m_name), (t_to_um, t_name) = processed_to_um(moving), processed_to_um(target)
            matrix = np.linalg.inv(t_to_um) @ np.linalg.inv(to_fixed_um[t_name]) @ to_fixed_um[m_name] @ m_to_um
            height, width = moving.image.shape[:2]
            xs, ys = np.meshgrid(np.linspace(0, width, 20), np.linspace(0, height, 20))
            on_moving = np.c_[xs.ravel(), ys.ravel()]
            on_target = on_moving @ matrix[:2, :2].T + matrix[:2, 2]
            moving.match_dict[target].matched_kp1_xy, moving.match_dict[target].matched_kp2_xy = on_moving, on_target
            target.match_dict[moving].matched_kp1_xy, target.match_dict[moving].matched_kp2_xy = on_target, on_moving
        return rigid

    registration.Valis.rigid_register_partial = rigid_register_partial


def _bilinear(xy, dxdy, displacement_shape_rc=None):
    points = np.atleast_2d(np.asarray(xy, float))
    if displacement_shape_rc is not None and tuple(displacement_shape_rc) != tuple(dxdy[0].shape):
        raise ValueError("Displacement grid dimensions do not match")
    moved = points.copy()
    for axis in range(2):
        moved[:, axis] += map_coordinates(dxdy[axis], [points[:, 1], points[:, 0]], order=1, mode="nearest", prefilter=False)
    return moved[0] if np.ndim(xy) == 1 else moved


@contextlib.contextmanager
def bilinear_points():
    """Inside: warp_tools.warp_xy_non_rigid samples the field bilinearly; the spline fit takes hours per point map."""
    spline = warp_tools.warp_xy_non_rigid
    warp_tools.warp_xy_non_rigid = _bilinear
    try:
        yield
    finally:
        warp_tools.warp_xy_non_rigid = spline


def hematoxylin(rgb, glass):
    """Hematoxylin optical density of RGB pixels (>= 0): OD = -ln(RGB / glass), projected with skimage's fixed H&E-DAB
    matrix. One matrix for every pixel, so the result does not depend on which other pixels are in the image or tile."""
    from skimage.color import hed_from_rgb
    glass = np.asarray(glass, np.float32)  # a float64 or per-channel glass would make the result float64
    od = np.maximum(-np.log(np.maximum(rgb.astype(np.float32), 1) / glass), 0)
    return np.maximum(od @ hed_from_rgb[:, 0].astype(np.float32), 0)


class Hematoxylin(preprocessing.HEDeconvolution):
    """Hematoxylin of an H&E image or micro tile with one fixed stain matrix and the slide's glass brightness, scaled by
    the slide's hematoxylin ceiling h_max to 0-255 (hematoxylin()). Keeps HEDeconvolution's tissue mask.
    HEDeconvolution fits stain vectors (Macenko) to each image and each micro tile separately, from the pixels darker
    than the glass: with the real glass brightness a tile of pure glass has none, and np.linalg.eigh fails (mDVP15 job
    3772879: LinAlgError after 2.5 h of micro registration); every other tile gets its own stain vectors."""

    def process_image(self, glass, h_max, *args, **kwargs):
        return (np.clip(hematoxylin(np.asarray(self.image)[..., :3], glass) / h_max, 0, 1) * 255).astype(np.float32)
