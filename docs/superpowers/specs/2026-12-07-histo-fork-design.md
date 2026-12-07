# VALIS fork for histo: design

## Intent

`josenimo/valis` (fork of MathOnco/valis at v1.2.0, MIT) becomes the single source of truth for the
VALIS that histo and Levente's registration-only pipeline run: VALIS with our fixes in its source,
and the container image both use. Each pipeline lives in its own repo. By us, for us: nothing is
upstreamed to MathOnco.

Today the same fixes live in three copies (Levente's `scripts/valis_fixes.py`, histo's
`bin/he_valis_fixes.py`, histo's `tools/containers/valis/valis_fixes.py`), patched in at run time
by rewriting source text, and the image is built by hand on a laptop and was never pushed.

## Goals

1. Levente's VALIS fixes written into the VALIS source, one commit each.
2. GPU fixes: upstream PR #239 (open, MIT) and a float32 cast for LightGlue.
3. An offline container image (CPU and CUDA), built and published by GitHub Actions.

## Non-goals and anti-goals

- No upstreaming; no PRs to MathOnco.
- No VALIS behaviour change beyond the listed fixes. Upstream code otherwise untouched, so
  merging a future upstream release stays a normal merge.
- No runtime network: every weight and jar is in the image (histo cluster rule).
- Upstream's own `Dockerfile` and `docker/` are left alone.
- No pipeline code. Levente's scripts stay in `leventetn/valis_registration_pipeline`, histo's
  in histo. Each switches to this VALIS (image, or pip from a tag) in its own repo, separately:
  histo on `feat/he-integration`, Levente in his repo.

## Constraints

- Cluster: Linux amd64, SLURM, Apptainer with read-only `.sif`, unreliable internet.
- Mac: arm64; amd64 images run under emulation.
- Commits by the assistant on feature branches; the user pushes, opens PRs, tags and changes
  GitHub settings.
- Pins as in Levente's `envs/valis.yml` (Python 3.11, numpy 1.26.4, torch 2.14.1, libvips 8.18.7, ...).

## Approaches considered

1. **Fixes in VALIS source** (chosen by the user). Each fix is a readable diff with a test; the
   fork has its own version; the runtime patch module and its "1.2.0 only" guard disappear.
2. **Keep `valis_fixes.py` as a run-time patch** inside the fork, VALIS untouched. Rejected: the
   fork of VALIS would then be pointless, and the fixes stay hidden in text rewrites.

## Design

### Source and sync

- Fixes and pins come from Levente's repo `leventetn/valis_registration_pipeline`, branch
  `benchmark-series-nuclei` at `85a88e5` (newest; `main` at `4832625` lacks the per-axis
  `given_rigid` fix): `scripts/valis_fixes.py`, `scripts/images.py` (`hematoxylin`),
  `envs/valis.yml`. Read from `/Volumes/AG_Coscia/Levente/valis_registration_pipeline`,
  read-only. He agreed to MIT, like VALIS.
- Fork branches: `main` is our source of truth (no upstream mirror). Work on feature branches,
  PR into `main`. Tags `v1.2.N`. Upstream sync = merge an upstream tag into `main`
  through a PR.
- Package version `1.2.N` in `pyproject.toml`, starting at `1.2.1`; package name stays
  `valis-wsi`. Accepted: an upstream 1.2.1 would share the number; on an upstream sync we
  continue our count above theirs.

### VALIS fixes (one commit each, credited to Levente's commit)

In place, in the upstream function they fix:

1. `Valis.prep_images_for_large_non_rigid_registration`: per-slide `dxdy` in the warp loop.
2. `NonRigidZImage.calc_deformation`: de-indent `bk_dxdy_from_ref = bk_dxdy + moving_bk_dxdy`.
3. `NonRigidTileRegistrar.reg_tile`: edge test only when both tiles are sRGB.
4. `NonRigidTileRegistrar.calc`: `pqdm(..., exception_behaviour='immediate')`.
5. `Valis.measure_error`: drop the reference's stale zero field first (same checks and
   refusal as `_drop_stale_reference_field`).
6. `valtils.get_ncpus_available`: `max(2, SLURM_CPUS_PER_TASK)` when set, else upstream's
   affinity / `cpu_count` logic (respects cgroups better than `os.cpu_count()`).

From histo's image findings (`tools/containers/valis/README.md`), in place:

9. `Valis.cleanup`: with `non_rigid_registrar_cls=None` it raises `AttributeError`
   (`non_rigid_reg_kwargs`) and `register()` returns `(None, None, None)`.
10. `slide_io.init_jvm`: saving `bf_formats.txt` inside the package fails on a read-only `.sif`;
    the file is only a cache, so an `OSError` there is skipped with a warning.

New module `valis/histo.py` for what is an addition, not a fix, same behaviour and names as in
Levente's file: `given_rigid` (per-axis version), `bilinear_points`, `Hematoxylin`, and
`hematoxylin` (copied from his `images.py`; `Hematoxylin` needs it). Note for Levente's
migration, not done here: importing VALIS loads torch and builds the DISK + LightGlue matcher,
so his `images.py` should import `hematoxylin` from `valis.histo` inside the function, keeping
`place.py`, `qc.py`, `landmarks.py` free of VALIS.

GPU, in place:

7. PR #239 ("Fix transfer of data from GPU to CPU after computation"), applied as a commit
   crediting its author; only the `valis/` files, not `examples/`.
8. `LightGlueMatcher` (`feature_matcher.py`): cast keypoints and descriptors to float32 at every
   `torch.from_numpy` site. Symptom: with `check_for_reflections=True` the flipped keypoints are
   float64 and LightGlue fails with "expected m1 and m2 to have the same dtype"; `register()`
   swallows it and returns `None`. Idea from nf-austin/valis's Dockerfile (no licence, so
   rewritten, credited in the commit). Test: float64 inputs to the matcher.

Each fix has a pytest test in `tests/histo/` that fails before and passes after, on a small
synthetic case. Where a fix cannot be shown that small (2, 5 likely), a smoke test that runs the
code path on a tiny synthetic pair, and the commit says so.

### Image: `docker/histo/`

- Based on histo's `tools/containers/valis/` (micromamba, offline, read-only-safe), changed to:
  install VALIS from this checkout (not PyPI); pins defined once, in
  `docker/histo/environment.yml` (Levente's `envs/valis.yml` at `85a88e5` without `valis-wsi`
  and without `instanseg-torch`, which only his evaluation uses); build arg for CPU or CUDA
  torch. The same file is the conda env for anyone installing outside the image.
- Bio-Formats 8.5.0 by sha256. Weights baked: DISK, LightGlue, RAFT (Levente's configs use it).
  DeDoDe and DINOv2 dropped (unused, 1.2 GB).
- `check_image.py` (from histo): versions, bundled JVM jar, a rigid registration, offline and
  read-only; it also asserts the installed version equals the image tag.
- Thread caps for libraries are histo's job (Nextflow `task.cpus`), not the image's.

### CI: `.github/workflows/histo-image.yml`

- Pull request into `main`: build CPU image, run `tests/histo` and `check_image.py` in it
  offline. No push.
- Tag `v1.2.*`: build CPU and CUDA, push to `ghcr.io/josenimo/valis:1.2.N` and
  `1.2.N-cuda`. Histo pins by digest.
- Delete `python-publish.yml` (no PyPI release from the fork).

### Docs

- `README.histo.md` at the root: purpose, what differs from upstream (the fix list), branches,
  tags, image names, how to install with pip from a tag, how to sync upstream, and the two
  pipelines that use it.
- Names: module `valis/histo.py` (my call; "histo" names the lab's stack), version and tags
  `1.2.N` / `v1.2.N` (user's call).

## Left to the builder

- Test design per fix, within the rule above.
- How the Dockerfile installs the CPU or CUDA torch from the one `environment.yml`.
- CUDA torch wheel variant matching torch 2.14.1 and the base image.
- Upstream `ci.yml` / `doc_checks.yml` now run on our `main`: keep, fix or delete them, so CI
  on `main` is green and meaningful.
