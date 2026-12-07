"""VALIS on a SLURM node and in a read-only install (fixes 6, 9, 10)."""

import os

import pytest

from valis import valtils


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
