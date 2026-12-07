# VALIS for histo

This fork of [VALIS](https://github.com/MathOnco/valis) 1.2.0 is the VALIS our lab runs: histo (H&E
against multiplex IF) and Levente's registration pipeline. It carries our fixes in the VALIS source
and builds one offline container image that both use. Nothing here goes back to MathOnco. Upstream's
own docs are in [README.rst](README.rst).

## What differs from upstream VALIS 1.2.0

| # | Fix | Commit |
|---|-----|--------|
| 1 | Large non-rigid registration warps each slide with its own field, not the last slide's | `c64004e` |
| 2 | Tiled micro-registration without a mask no longer fails (`UnboundLocalError`) | `f90fed1` |
| 3 | Tile edge test only when both tiles are RGB (H&E tile against a grey IF tile) | `4274474` |
| 4 | A failing tile raises its own error (once the other tiles finish), not a later stitching error | `474a635` |
| 5 | `measure_error` drops the reference's stale zero field (crash on whole slides) | `5bd8294` |
| 6 | VALIS's worker pools use the CPUs SLURM gave the job (at least 2), not every core of the node | `5c3194d` |
| 7 | GPU: tensors move to the CPU before numpy (upstream PR #239) | `414065c` |
| 8 | LightGlue: inputs cast to float32 (reflection search failed silently) | `b1e8efd` |
| 9 | Rigid-only registration (`non_rigid_registrar_cls=None`) finishes cleanly | `d6b14bf` |
| 10 | A read-only install (`.sif`) skips saving the Bio-Formats list, with a warning | `2f74d97` |
| 11 | scikit-image 0.26: per-axis scale via `AffineTransform` (default `crop="overlap"` failed) | `d350cb3` |
| | GPU: the device transfers PR #239 missed (DeDoDe, brute-force rotation) | `2c8003d` |
| | Bundled Bio-Formats list matches the pinned 8.5.0 | `5a30c83` |
| | Bio-Formats list saved only when it changed (no warning in the image) | `bc52abb` |

Fixes 1–6 come from Levente Temesvári-Nagy's `scripts/valis_fixes.py`. Each fix has a test in
`tests/histo/`.

Known upstream bugs, **not** fixed here:

- `LightGlueMatcher.match_images` builds `t_kp2`/`t_desc2` from `kp2_xy`/`desc2` instead of
  `r_kp2`/`r_desc2`, so it fails when no features are passed in.
- The brute-force rotation path indexes numpy arrays with device `idxs` (not CUDA-safe).

## `valis.histo`

Additions, not fixes (`from valis import histo`):

| Name | What it does |
|------|--------------|
| `given_rigid(px_to_um, size_px, fixed_um_to_other_um, fixed, other)` | Makes the rigid step reproduce a known transformation; per-axis scale; a second call replaces the first |
| `bilinear_points()` | Context manager: point export samples the displacement field bilinearly (the spline fit takes hours) |
| `hematoxylin(rgb, glass)` | Hematoxylin optical density with one fixed stain matrix |
| `Hematoxylin` | H&E processor built on `hematoxylin()`, instead of a per-tile Macenko fit |

## Versions and images

- Version `1.2.N` in `pyproject.toml` and `valis/__init__.py`; git tag `v1.2.N` on `main`.
- Every pull request into `main` builds the CPU image and runs `docker/histo/check_image.py` and
  `tests/histo` in it, offline (`.github/workflows/histo-image.yml`).
- Pushing a tag `v1.2.N` publishes two images, tagged only after `check_image.py` passed in
  both. If the tag does not match `pyproject.toml`, nothing is published.

| Image | torch |
|-------|-------|
| `ghcr.io/josenimo/valis:1.2.N` | CPU |
| `ghcr.io/josenimo/valis:1.2.N-cuda` | CUDA 13.0 |

The images need no network at run time: Bio-Formats 8.5.0 and the DISK, LightGlue and RAFT weights
are inside (DeDoDe and DINOv2-based options would still download theirs), and they run read-only
(Apptainer `.sif`). `/opt/pip-freeze.txt` and `/opt/conda-explicit.txt` list what is installed.
Pins live in `docker/histo/environment.yml`.

Pipelines pin an image by digest (`ghcr.io/josenimo/valis@sha256:...`), so a re-pushed tag cannot
change what they run. The tag's Actions run prints both digests in its summary.

GHCR packages start private and the cluster cannot pull private images: after the first publish, set
the package `valis` to public (GitHub, Packages, `valis`, Package settings).

To release: bump the version in `pyproject.toml`, `valis/__init__.py` and
`tests/histo/test_version.py`, PR into `main`, merge, then tag `v1.2.N` on `main` and push the tag.

## Install without the image

```bash
mamba env create -f docker/histo/environment.yml
mamba run -n valis pip install "git+https://github.com/josenimo/valis@v1.2.2"
```

Outside the image, the first `init_jvm` downloads Bio-Formats from Maven, so it needs network once.

## Develop

```bash
mamba create -y -n valis-dev -c conda-forge python=3.11 libvips=8.18.7 pyvips=3.2.0 openjdk=17 maven=3.10.0 pip
mamba run -n valis-dev pip install -e . pytest
mamba run -n valis-dev pytest tests/histo -q
docker buildx build --platform linux/amd64 --load -t valis-histo:dev -f docker/histo/Dockerfile --build-arg TORCH=cpu .
docker run --rm --platform linux/amd64 --user 1000:1000 --network none --read-only --tmpfs /tmp -e HOME=/tmp valis-histo:dev python /opt/check_image.py
docker run --rm --platform linux/amd64 --user 1000:1000 --network none --read-only --tmpfs /tmp -e HOME=/tmp -v "$PWD/tests:/work/tests:ro" -w /work valis-histo:dev pytest tests/histo -q -p no:cacheprovider
```

Both commands run as a non-root user, as Apptainer does; CI runs them the same way.

Branches: work on a feature branch, PR into `main`. `main` is ours; there is no upstream mirror.

## Sync with upstream

Upstream tags share our `v1.2.N` names, so fetch them under `upstream/`:

```bash
git remote add upstream https://github.com/MathOnco/valis.git   # once, if missing
git config remote.upstream.tagOpt --no-tags          # once
git fetch upstream "refs/tags/v1.2.2:refs/tags/upstream/v1.2.2"
git switch -c sync-upstream-1.2.2 main
git merge upstream/v1.2.2                            # keep our fixes when resolving
```

Then bump our N above both ours and theirs, run the tests, and PR into `main`.

## Switching histo or Levente's pipeline to this VALIS

| Before | After |
|--------|-------|
| `import valis_fixes` / `he_valis_fixes`, then `install()` | Nothing to install: the fixes are in VALIS; `from valis import histo` |
| `given_rigid(..., width_px={name: w})` (histo's `bin/he_valis_fixes.py`) | `histo.given_rigid(..., size_px={name: (w, h)})` |
| histo `bin/he_register.py` (~line 64): tolerance for the width-only scale | Remove it: `given_rigid` now scales each axis |
| `slide_io.BF_FORMAT_F` redirect, `non_rigid_reg_kwargs = {}` workaround | Not needed (fixes 9, 10) |
| Levente's `images.py`: its own `hematoxylin` | `from valis.histo import hematoxylin` inside the function, so `place.py`, `qc.py`, `landmarks.py` do not load torch |

Rigid-only registration with `do_rigid=False` needs an explicit `feature_detector_cls`: VALIS's
default (`None`) crashes. The tests and Levente use `VggFD` with `matcher=Matcher()`.
