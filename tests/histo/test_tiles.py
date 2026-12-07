"""NonRigidTileRegistrar on an H&E / IF pair (fixes 3 and 4)."""

import numpy as np
import pytest

from valis.non_rigid_registrars import NonRigidTileRegistrar


def test_tile_exception_surfaces():
    reg = object.__new__(NonRigidTileRegistrar)
    reg.n_tiles = 2
    reg.reg_tile = lambda **_: (_ for _ in ()).throw(ValueError("boom"))
    with pytest.raises(ValueError, match="boom"):
        reg.calc()


def test_tiled_micro_he_against_grey(registered_pair, tiled_micro):
    tiled_micro(registered_pair)
    he = registered_pair.get_slide("he")
    assert he.stored_dxdy, "tiled micro registration did not update the H&E field"
    assert np.any(np.asarray(he.bk_dxdy) != 0)
