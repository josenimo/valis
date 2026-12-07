"""GPU paths (fixes 7 and 8); CI has no CUDA, so fix 7 is guarded by a source scan."""

import re
from pathlib import Path

import numpy as np
import tifffile

import valis
from valis import feature_detectors, feature_matcher


def test_no_numpy_from_device_tensor():
    # .numpy() on a CUDA tensor raises; every .detach() ... .numpy() chain must pass through .cpu()
    no_cpu = re.compile(r"\.detach\(\)((?!\.cpu\(\)).)*\.numpy\(\)")
    offenders = [f"{f.name}:{i}" for f in sorted(Path(valis.__file__).parent.glob("*.py"))
                 for i, line in enumerate(f.read_text().splitlines(), 1) if no_cpu.search(line)]
    assert not offenders, f".numpy() after .detach() without .cpu(): {offenders}"


def test_lightglue_float64_inputs(pair_dir):
    # reflection search flips keypoints in numpy float64; LightGlue's weights are float32
    fd = feature_detectors.DiskFD()
    grey = tifffile.imread(pair_dir / "if.tif")
    he = (255 - tifffile.imread(pair_dir / "he.tif").mean(axis=2)).astype(np.uint8)
    (kp1, desc1), (kp2, desc2) = (fd.detect_and_compute(img) for img in (grey, he))
    f64 = [a.astype(np.float64) for a in (desc1, kp1, desc2, kp2)]
    matcher = feature_matcher.LightGlueMatcher(feature_detector=fd)
    _, filtered12, _, _ = matcher.match_images(grey, he, *f64)
    assert filtered12.n_matches >= 1
