"""Non-rigid displacement fields must stay with their own slide (fixes 1 and 2)."""

import numpy as np
import pyvips

from valis import registration, warp_tools


def _register(src_dir, dst_dir):
    registrar = registration.Valis(str(src_dir), str(dst_dir))
    registrar.register()
    return registrar


def _bk_field(slide):
    """bk_dxdy as a (2, rows, cols) array, whether VALIS holds it as numpy or vips."""
    field = slide.bk_dxdy
    if isinstance(field, pyvips.Image):
        return warp_tools.vips2numpy(field).transpose(2, 0, 1)
    return np.asarray(field)


def test_large_non_rigid_warps_each_slide_with_its_own_field(trio_dir, tmp_path, monkeypatch):
    registrar = _register(trio_dir, tmp_path)
    slides = list(registrar.slide_dict.values())
    # The normalisation loop of fix 1 runs only with a norm_method and grey images
    assert registrar.norm_method is not None
    assert not any(s.is_rgb for s in slides)
    fields = [np.asarray(s.bk_dxdy) for s in slides]
    assert not all(np.array_equal(fields[0], f) for f in fields[1:])

    calls = []
    warp_img = warp_tools.warp_img

    def spy(*args, **kwargs):
        calls.append((kwargs.get("M"), kwargs.get("bk_dxdy")))
        return warp_img(*args, **kwargs)

    monkeypatch.setattr(warp_tools, "warp_img", spy)
    # Same arguments as register_micro
    registrar.prep_images_for_large_non_rigid_registration(
        max_img_dim=registration.DEFAULT_MAX_MICRO_REG_SIZE,
        processor_dict=registrar.create_img_processor_dict(),
        updating_non_rigid=True,
        mask=registrar.get_ref_slide().non_rigid_reg_mask.copy(),
        rgb=False)

    # Calls that warp a slide with its rigid M must use that slide's field
    for slide, field in zip(slides, fields):
        used = [dxdy for M, dxdy in calls if M is slide.M]
        assert used, f"{slide.name} was never warped"
        for dxdy in used:
            assert np.array_equal(np.asarray(dxdy), field), f"{slide.name} warped with another slide's field"


def test_tiled_micro_without_mask_keeps_fields(trio_dir, tmp_path, tiled_micro):
    registrar = _register(trio_dir, tmp_path)
    ref = registrar.get_ref_slide()
    moving = [s for s in registrar.slide_dict.values() if s is not ref]
    before = {s.name: _bk_field(s) for s in moving}
    tiled_micro(registrar)

    for slide in moving:
        after = _bk_field(slide)
        assert after.shape == before[slide.name].shape
        # The coarse field alone is nonzero, so check micro registration added to it
        assert not np.array_equal(after, before[slide.name]), f"{slide.name} lost its micro field"
