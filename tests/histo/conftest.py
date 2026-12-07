import pytest

from valis import registration

from . import synthetic


@pytest.fixture(scope="session")
def pair_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("pair")
    synthetic.write_pair(d)
    return d


@pytest.fixture(scope="session")
def trio_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("trio")
    synthetic.write_grey_trio(d)
    return d


@pytest.fixture
def registered_pair(pair_dir, tmp_path):
    """The pair after register(): grey IF the reference, RGB H&E moving."""
    registrar = registration.Valis(str(pair_dir), str(tmp_path), reference_img_f=str(pair_dir / "if.tif"))
    registrar.register()
    return registrar


@pytest.fixture
def tiled_micro(monkeypatch):
    """run(registrar): register_micro through NonRigidTileRegistrar and without a mask."""
    def run(registrar):
        # VALIS tiles only above TILER_THRESH_GB of estimated memory; small images need it at 0
        monkeypatch.setattr(registration, "TILER_THRESH_GB", 0)
        # align_to_reference: register_to_ref gives calc_deformation no mask; reference as histo passes it
        return registrar.register_micro(max_non_rigid_registration_dim_px=registration.DEFAULT_MAX_MICRO_REG_SIZE,
                                        reference_img_f=registrar.get_ref_slide().src_f,
                                        align_to_reference=True, tile_wh=256)
    return run
