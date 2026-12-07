"""NonRigidTileRegistrar on an H&E / IF pair (fixes 3 and 4)."""

import pytest

from valis.non_rigid_registrars import NonRigidTileRegistrar


def test_tile_exception_surfaces():
    reg = object.__new__(NonRigidTileRegistrar)
    reg.n_tiles = 2
    reg.reg_tile = lambda **_: (_ for _ in ()).throw(ValueError("boom"))
    with pytest.raises(ValueError, match="boom"):
        reg.calc()
