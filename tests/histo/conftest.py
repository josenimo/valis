import pytest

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
