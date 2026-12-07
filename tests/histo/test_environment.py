"""VALIS on a SLURM node and in a read-only install (fixes 6, 9, 10)."""

import os
import re

import numpy as np
import pytest

from valis import registration, slide_io, valtils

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


def _read_only_dir(tmp_path):
    d = tmp_path / "ro"
    d.mkdir(mode=0o500)
    return d / "bf_formats.txt"


def _under_a_file(tmp_path):
    # Unwritable even for root, who ignores directory permissions
    (tmp_path / "file").touch()
    return tmp_path / "file" / "bf_formats.txt"


@pytest.mark.parametrize("target", [
    pytest.param(_read_only_dir, marks=pytest.mark.skipif(os.geteuid() == 0, reason="root ignores 0o500")),
    _under_a_file,
])
def test_save_bf_formats_unwritable(monkeypatch, tmp_path, target):
    bf_format_f = str(target(tmp_path))
    monkeypatch.setattr(slide_io, "BF_FORMAT_F", bf_format_f)
    with pytest.warns(UserWarning, match=re.escape(bf_format_f)):
        slide_io._save_bf_formats([".tif"])


def test_save_bf_formats_skips_unchanged(monkeypatch, tmp_path, recwarn):
    f = tmp_path / "bf_formats.txt"
    f.write_text(".tif\n.svs\n")
    f.chmod(0o444)  # a .sif ships the list read-only
    os.utime(f, ns=(10**9, 10**9))  # a write would move mtime, even as root
    monkeypatch.setattr(slide_io, "BF_FORMAT_F", str(f))
    slide_io._save_bf_formats([".tif", ".svs"])
    assert f.stat().st_mtime_ns == 10**9
    assert not recwarn.list


def test_save_bf_formats_writes_changed(monkeypatch, tmp_path):
    f = tmp_path / "bf_formats.txt"
    f.write_text(".tif\n")
    monkeypatch.setattr(slide_io, "BF_FORMAT_F", str(f))
    slide_io._save_bf_formats([".tif", ".svs"])
    assert f.read_text() == ".tif\n.svs\n"
