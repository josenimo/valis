"""VALIS on a SLURM node and in a read-only install (fixes 6, 9, 10)."""

import os

import numpy as np
import pytest

from valis import registration, valtils

from .synthetic import SHIFT_XY


@pytest.fixture
def node_cpus(monkeypatch):
    """A host with 8 CPUs in its affinity mask, whatever the real host has."""
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(8)), raising=False)
    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)


@pytest.mark.parametrize(("slurm", "expected"), [("3", 3), ("1", 2), (None, 8)])
def test_ncpus_from_slurm(node_cpus, monkeypatch, slurm, expected):
    if slurm is not None:
        monkeypatch.setenv("SLURM_CPUS_PER_TASK", slurm)
    assert valtils.get_ncpus_available() == expected


def test_rigid_only_register(pair_dir, tmp_path):
    registrar = registration.Valis(str(pair_dir), str(tmp_path), reference_img_f=str(pair_dir / "if.tif"),
                                   align_to_reference=True, non_rigid_registrar_cls=None)
    rigid, _, _ = registrar.register()
    # register() catches its own errors and returns None
    assert rigid is not None
    xy = np.array([[100.0, 100.0], [400.0, 300.0]])
    moved = registrar.get_slide("he").warp_xy_from_to(xy, registrar.get_slide("if"), non_rigid=False)
    assert np.abs(moved - (xy + SHIFT_XY)).max() < 3
