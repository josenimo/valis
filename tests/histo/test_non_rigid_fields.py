"""Non-rigid displacement fields must stay with their own slide (fixes 1 and 2)."""

import numpy as np

from valis import registration, warp_tools


def _register(src_dir, dst_dir):
    registrar = registration.Valis(str(src_dir), str(dst_dir))
    registrar.register()
    return registrar


def test_large_non_rigid_warps_each_slide_with_its_own_field(trio_dir, tmp_path, monkeypatch):
    registrar = _register(trio_dir, tmp_path)
    slides = list(registrar.slide_dict.values())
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


def test_tiled_micro_without_mask_keeps_fields(trio_dir, tmp_path, monkeypatch):
    registrar = _register(trio_dir, tmp_path)
    # Force NonRigidTileRegistrar (vips fields) on small images
    monkeypatch.setattr(registration, "TILER_THRESH_GB", 0)
    # align_to_reference: register_to_ref gives calc_deformation no mask
    registrar.register_micro(max_non_rigid_registration_dim_px=registration.DEFAULT_MAX_MICRO_REG_SIZE,
                             align_to_reference=True, tile_wh=256)

    ref = registrar.get_ref_slide()
    for slide in registrar.slide_dict.values():
        if slide is not ref:
            assert np.any(np.asarray(slide.bk_dxdy) != 0), f"{slide.name} lost its field"
