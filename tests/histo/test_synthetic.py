from itertools import combinations

import numpy as np
import tifffile


def test_synthetic_shapes(pair_dir, trio_dir):
    grey = tifffile.imread(pair_dir / "if.tif")
    rgb = tifffile.imread(pair_dir / "he.tif")
    assert grey.ndim == 2 and grey.dtype == np.uint8
    assert rgb.shape == (512, 512, 3) and rgb.dtype == np.uint8

    slides = [tifffile.imread(f) for f in sorted(trio_dir.glob("*.tif"))]
    assert len(slides) == 3
    for s in slides:
        assert s.shape == (512, 512) and s.dtype == np.uint8
    for a, b in combinations(slides, 2):
        assert np.abs(a.astype(int) - b.astype(int)).mean() > 1
