"""valis.histo: given_rigid, bilinear_points, Hematoxylin (from Levente's valis_fixes.py)."""

import numpy as np
import pytest
import tifffile
from scipy.ndimage import map_coordinates
from skimage import transform

from valis import feature_detectors, feature_matcher, histo, registration, warp_tools

from . import synthetic

GLASS = (240, 240, 240)
HE_WH = (512, 497)  # non-square: VALIS rounds the two axes of its small image differently


def test_hematoxylin_glass_is_zero():
    rgb = np.array([[GLASS, (120, 60, 160)]], np.uint8)
    h = histo.hematoxylin(rgb, GLASS)
    assert h.dtype == np.float32
    assert h[0, 0] == 0
    assert h[0, 1] > 0


def test_hematoxylin_processor_on_glass_tile(tmp_path):
    tile = np.full((64, 64, 3), 240, np.uint8)
    tifffile.imwrite(tmp_path / "glass.tif", tile, photometric="rgb")
    processor = histo.Hematoxylin(image=tile, src_f=str(tmp_path / "glass.tif"), level=0, series=0)
    out = processor.process_image(glass=240.0, h_max=1.0)
    assert out.dtype == np.float32
    assert np.all(out == 0)


def test_bilinear_constant_and_ramp():
    rows, cols = np.mgrid[:20, :30].astype(float)
    xy = np.array([[3.3, 4.7], [10.0, 2.5]])
    with histo.bilinear_points():
        constant = [np.full((20, 30), 3.0), np.full((20, 30), -2.0)]
        assert np.allclose(warp_tools.warp_xy_non_rigid(xy, constant), xy + (3, -2))

        # Bilinear interpolation is exact for a field linear in x and y
        ramp = [0.5 * cols + 0.25 * rows, -0.1 * cols + 2.0 * rows]
        x, y = xy[0]
        expected = (x + 0.5 * x + 0.25 * y, y - 0.1 * x + 2.0 * y)
        assert np.allclose(warp_tools.warp_xy_non_rigid(xy[0], ramp), expected)

        with pytest.raises(ValueError):
            warp_tools.warp_xy_non_rigid(xy, constant, displacement_shape_rc=(21, 30))


def test_bilinear_restores_on_exception():
    spline = warp_tools.warp_xy_non_rigid
    with pytest.raises(RuntimeError):
        with histo.bilinear_points():
            assert warp_tools.warp_xy_non_rigid is not spline
            raise RuntimeError
    assert warp_tools.warp_xy_non_rigid is spline


@pytest.fixture
def restore_rigid(monkeypatch):
    """given_rigid patches a class attribute: put the original back after the test."""
    monkeypatch.setattr(registration.Valis, "rigid_register_partial", registration.Valis.rigid_register_partial)


@pytest.fixture(scope="module")
def rotated_pair(tmp_path_factory):
    """'0_if.tif' (grey, 512 px) and '1_he.tif' (RGB, HE_WH), and the IF px -> H&E px similarity between them."""
    d = tmp_path_factory.mktemp("rotated")
    field = synthetic._tissue(600, centre=290)
    tifffile.imwrite(d / "0_if.tif", (field[: synthetic.SIZE, : synthetic.SIZE] * 255).astype(np.uint8))
    centre = np.array(HE_WH) / 2
    if_to_he = (transform.SimilarityTransform(translation=-centre)
                + transform.SimilarityTransform(rotation=np.deg2rad(7))
                + transform.SimilarityTransform(translation=centre)).params
    if_to_he = if_to_he @ transform.SimilarityTransform(translation=-np.array(synthetic.SHIFT_XY)).params
    ys, xs = np.mgrid[: HE_WH[1], : HE_WH[0]].astype(float)
    he_in_if = np.c_[xs.ravel(), ys.ravel()] @ np.linalg.inv(if_to_he)[:2, :2].T + np.linalg.inv(if_to_he)[:2, 2]
    crop = map_coordinates(field, [he_in_if[:, 1], he_in_if[:, 0]], order=1, cval=0).reshape(HE_WH[1], HE_WH[0])
    tifffile.imwrite(d / "1_he.tif", (255 - crop[..., None] * np.array([60, 140, 90])).astype(np.uint8),
                     photometric="rgb")
    return d, if_to_he


def _given_rigid(if_to_he):
    um_per_px = {"if": 0.5, "he": 0.25}
    histo.given_rigid(px_to_um={name: np.diag([um, um, 1.0]) for name, um in um_per_px.items()},
                      size_px={"if": (synthetic.SIZE, synthetic.SIZE), "he": HE_WH},
                      fixed_um_to_other_um=np.diag([0.25, 0.25, 1]) @ if_to_he @ np.diag([2.0, 2.0, 1]),
                      fixed="if", other="he")


def _register(src, dst):
    """Rigid-only, seeded as histo does; IF points mapped to the H&E, in H&E px."""
    registrar = registration.Valis(str(src), str(dst), reference_img_f=str(src / "0_if.tif"), align_to_reference=True,
                                   do_rigid=False, imgs_ordered=True, crop_for_rigid_reg=False,
                                   # rigid_register_partial detects features only with an explicit detector
                                   feature_detector_cls=feature_detectors.VggFD, matcher=feature_matcher.Matcher(),
                                   transformer_cls=transform.AffineTransform, non_rigid_registrar_cls=None,
                                   max_image_dim_px=300, max_processed_image_dim_px=300)
    rigid, _, _ = registrar.register()
    assert rigid is not None
    xy = np.array([[60.0, 60.0], [450.0, 70.0], [70.0, 440.0], [420.0, 400.0], [256.0, 256.0]])
    return xy, registrar.get_slide("0_if").warp_xy_from_to(xy, registrar.get_slide("1_he"), non_rigid=False)


def test_given_rigid_reproduces_transform(rotated_pair, restore_rigid, tmp_path):
    src, if_to_he = rotated_pair
    _given_rigid(if_to_he)
    xy, moved = _register(src, tmp_path)
    truth = xy @ if_to_he[:2, :2].T + if_to_he[:2, 2]
    # Exact by construction; the width-only scale of the old patch is off by ~0.3 px in y here
    assert np.abs(moved - truth).max() < 0.01


def test_given_rigid_twice_does_not_compound(rotated_pair, restore_rigid, tmp_path):
    src, if_to_he = rotated_pair
    _given_rigid(if_to_he)
    _, once = _register(src, tmp_path / "once")
    # An earlier call for other images (a previous core): a nested patch would look their names up and fail
    histo.given_rigid(px_to_um={"a": np.eye(3), "b": np.eye(3)}, size_px={"a": (10, 10), "b": (10, 10)},
                      fixed_um_to_other_um=np.eye(3), fixed="a", other="b")
    _given_rigid(if_to_he)
    _, twice = _register(src, tmp_path / "twice")
    assert np.allclose(once, twice)
