"""GPU paths (fixes 7 and 8); CI has no CUDA, so fix 7 is guarded by a source scan."""

from pathlib import Path

import valis


def test_no_numpy_from_device_tensor():
    # .numpy() on a CUDA tensor raises; every tensor must go through .cpu() first
    offenders = [f"{f.name}:{i}" for f in sorted(Path(valis.__file__).parent.glob("*.py"))
                 for i, line in enumerate(f.read_text().splitlines(), 1) if ".detach().numpy()" in line]
    assert not offenders, f".detach().numpy() without .cpu(): {offenders}"
