"""scikit-image 0.26 rejects an array `scale` in SimilarityTransform; per-axis scales go through AffineTransform."""

import numpy as np
import pytest

from valis import registration, warp_tools


def test_default_crop_registers_trio(trio_dir, tmp_path):
    registrar = registration.Valis(str(trio_dir), str(tmp_path))
    assert registrar.crop == registration.CROP_OVERLAP
    rigid, non_rigid, _ = registrar.register()
    assert rigid is not None and non_rigid is not None


@pytest.mark.parametrize("scale_rc", [(2, 2), (2, 3)])
def test_warp_map_scales_each_axis(scale_rc):
    small_rc = np.array([4, 6])
    big_rc = small_rc * scale_rc
    expected_r, expected_c = np.meshgrid(np.linspace(0, big_rc[0], small_rc[0]) / scale_rc[0],
                                         np.linspace(0, big_rc[1], small_rc[1]) / scale_rc[1], indexing="ij")

    # Output grid larger than the transform's grid: S maps it back per axis
    coord_map = warp_tools.get_warp_map(M=np.eye(3), transformation_dst_shape_rc=small_rc, dst_shape_rc=big_rc,
                                        transformation_src_shape_rc=small_rc, src_shape_rc=small_rc)
    assert np.allclose(coord_map, [expected_r, expected_c])

    # Source image larger than the one the transform was found on: in_S scales up per axis
    coord_map = warp_tools.get_warp_map(M=np.eye(3), transformation_dst_shape_rc=small_rc,
                                        transformation_src_shape_rc=small_rc, src_shape_rc=big_rc)
    grid_r, grid_c = np.indices(small_rc)
    assert np.allclose(coord_map, [grid_r * scale_rc[0], grid_c * scale_rc[1]])
