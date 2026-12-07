from importlib.metadata import version

import valis


def test_version():
    assert version("valis-wsi") == valis.__version__ == "1.2.2"
