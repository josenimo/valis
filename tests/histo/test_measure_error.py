"""measure_error after tiled micro registration: the reference's stale coarse field (fix 5)."""

import types

import numpy as np
import pandas as pd
import pytest

from valis.registration import Valis


def test_measure_error_after_tiled_micro(registered_pair, tiled_micro):
    # register() already drops the reference's zero field: VALIS stores it cropped, off the full grid
    ref = registered_pair.get_ref_slide()
    assert ref._bk_dxdy_np is None and ref._fwd_dxdy_np is None
    # Smoke test only: on 512 px images the stale field never crashed measure_error after tiled micro
    tiled_micro(registered_pair)
    assert isinstance(registered_pair.measure_error(), pd.DataFrame)


def _fake_registrar(field):
    ref = types.SimpleNamespace(stored_dxdy=False, _fwd_dxdy_np=field.copy(), _bk_dxdy_np=field.copy(),
                                fwd_dxdy=field.copy(), bk_dxdy=field.copy())
    return types.SimpleNamespace(get_ref_slide=lambda: ref, _full_displacement_shape_rc=(4, 4)), ref


def test_stale_field_refuses_nonzero():
    fake, _ = _fake_registrar(np.ones((2, 3, 3)))
    with pytest.raises(RuntimeError, match="nonzero displacement field"):
        Valis._drop_stale_reference_field(fake)


def test_stale_zero_field_dropped():
    fake, ref = _fake_registrar(np.zeros((2, 3, 3)))
    Valis._drop_stale_reference_field(fake)
    assert ref.fwd_dxdy is None and ref.bk_dxdy is None
