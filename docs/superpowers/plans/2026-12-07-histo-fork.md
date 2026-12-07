# VALIS fork for histo: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** VALIS 1.2.1 = upstream 1.2.0 + our fixes in source + `valis/histo.py`, and an offline CPU/CUDA image built and published by GitHub Actions.

**Architecture:** Bug fixes edit the upstream function they fix, one commit each, each with a test in `tests/histo/`. Additions (not fixes) live in the new module `valis/histo.py`. The image (`docker/histo/`) installs this checkout with pins from one `environment.yml`; CI tests every PR inside the CPU image and publishes both images on a `v1.2.*` tag.

**Tech Stack:** Python 3.11, VALIS, pyvips/libvips, torch/kornia (DISK, LightGlue, RAFT), Bio-Formats via JPype, pytest, micromamba Docker image, GitHub Actions, GHCR.

**Spec:** `docs/superpowers/specs/2026-12-07-histo-fork-design.md` (read it first).

## Global Constraints

- Repo: `~/Jose_BI/1_Repositories/valis`, branch `feat/histo-fork`, PR into `main` by the user. Commit, never push. `git add` explicit paths only.
- Commits: title under ~60 chars, body a few lines; end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Levente's source (read-only): `/Volumes/AG_Coscia/Levente/valis_registration_pipeline` at `85a88e5` (branch `benchmark-series-nuclei`). Git reads need `GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0=<that path>`. Credit commits from his code with `Co-authored-by: Levente Temesvári-Nagy` plus his email from `git log -1 --format=%ae 85a88e5`, and name `scripts/valis_fixes.py@85a88e5` in the body.
- Version `1.2.1` (`pyproject.toml` and `valis/__init__.py`); tags `v1.2.N`; images `ghcr.io/josenimo/valis:1.2.N` and `:1.2.N-cuda`.
- Pins: Levente's `envs/valis.yml` at `85a88e5`, minus `valis-wsi` and `instanseg-torch`.
- Bio-Formats 8.5.0, sha256 `c6e60665d53a334b66e4d635340151f403dfe57a64704c573dd4c03b873befb9`.
- No network at run time; nothing in the image may download on first use.
- Do not touch upstream's `Dockerfile`, `docker/`, `examples/`, or code outside the listed fixes.
- Code comments: one line of "why". Brief docs.

**Local dev env (Mac, native, for the TDD loop; CI in the image is the reference):**

```bash
mamba create -y -n valis-dev -c conda-forge python=3.11 libvips=8.18.7 pyvips=3.2.0 openjdk=17 maven=3.10.0 pip
mamba run -n valis-dev pip install -e . pytest
mamba run -n valis-dev pytest tests/histo -q
```

`tests/conftest.py` (upstream) starts the JVM for every session; on the Mac scyjava fetches Bio-Formats once.

## Review Focus

1. A run under SLURM with `SLURM_CPUS_PER_TASK=1` or unset: VALIS must still get ≥ 2 CPUs and never all cores of a shared node when SLURM says fewer (Task 4 test).
2. A read-only install (`.sif`): importing and `init_jvm` must work with the package directory unwritable (Task 4 test; Task 7 check runs `--read-only`).
3. `given_rigid` called twice in one process (histo registers several cores per task on retry): the patch must not wrap itself and compound (Task 6 test).
4. `bilinear_points` exited by an exception: the original `warp_xy_non_rigid` must be restored (Task 6 test).
5. A tag pushed whose version differs from `pyproject.toml`: publishing must stop, not push a mislabelled image (Task 8 check).

---

### Task 1: Test scaffold, synthetic images, version 1.2.1

**Files:**
- Modify: `pyproject.toml` (`version = "1.2.1"`), `valis/__init__.py` (`__version__ = "1.2.1"`)
- Create: `tests/histo/__init__.py`, `tests/histo/synthetic.py`, `tests/histo/conftest.py`, `tests/histo/test_version.py`

**Interfaces:**
- Produces: `synthetic.write_pair(dst: Path, shift_xy=(23, 17)) -> tuple[Path, Path]` (grey IF `if.tif`, RGB H&E `he.tif`; the textured lobed blob from histo's `tools/containers/valis/check_image.py`); `synthetic.write_grey_trio(dst: Path) -> list[Path]` (three grey 512 px slides, each a different smooth warp of one field). Fixtures in `tests/histo/conftest.py`: `pair_dir` and `trio_dir` (session-scoped tmp dirs with those files).

- [ ] **Step 1:** `test_version.py::test_version` asserts `importlib.metadata.version("valis-wsi") == valis.__version__ == "1.2.1"`. Run; expect FAIL (1.2.0).
- [ ] **Step 2:** Bump both version strings; `pip install -e .` again; run; expect PASS.
- [ ] **Step 3:** Write `synthetic.py` and the fixtures; `test_synthetic_shapes` asserts `if.tif` is 2-D uint8, `he.tif` is (512, 512, 3) uint8, the trio slides differ pairwise.
- [ ] **Step 4:** Run `pytest tests/histo -q`; expect PASS.
- [ ] **Step 5:** Commit `Version 1.2.1 and histo test scaffold`.

### Task 2: Non-rigid field fixes (Levente 1, 2)

**Files:**
- Modify: `valis/registration.py` (~4056, in `prep_images_for_large_non_rigid_registration`), `valis/serial_non_rigid.py` (~475, in `NonRigidZImage.calc_deformation`)
- Test: `tests/histo/test_non_rigid_fields.py`

**Interfaces:** Consumes `trio_dir`, `pair_dir`.

- [ ] **Step 1 (fix 1 test):** `test_large_non_rigid_warps_each_slide_with_its_own_field`: register the trio (rigid + default non-rigid), then call `prep_images_for_large_non_rigid_registration(..., updating_non_rigid=True)` with the arguments `register_micro` passes (~4903), with `warp_tools.warp_img` wrapped by a spy (monkeypatch) recording `bk_dxdy` per call. Assert the array recorded for slide i equals `registrar.get_slide(f).bk_dxdy` for that slide, for every slide. Run; expect FAIL (every slide gets the last one's field).
- [ ] **Step 2 (fix 1):** After `slide_obj = self.get_slide(img_f_list[i])` add `dxdy = slide_obj.bk_dxdy if updating_non_rigid else None`. Run; PASS. Commit `Large non-rigid: warp each slide with its own field`.
- [ ] **Step 3 (fix 2 test):** `test_tiled_micro_without_mask_keeps_fields`: register the pair, then `register_micro` with a `max_non_rigid_registration_dim_px` large enough relative to a small tile size that `NonRigidTileRegistrar` (vips displacement path) is used, and no mask. Assert it returns and the moving slide's `bk_dxdy` is not all zero. Run; expect FAIL (`bk_dxdy_from_ref` unbound, or fields dropped). If fix 3 must land first for this to reach the line, order fix 3 before fix 2 and say so in both commits.
- [ ] **Step 4 (fix 2):** De-indent `bk_dxdy_from_ref = bk_dxdy + moving_bk_dxdy` one level (out of `if reg_mask is not None:`). Run; PASS. Commit `Tiled micro: keep fields when no mask is given`.

### Task 3: Tile registrar fixes (Levente 3, 4) and stale reference field (Levente 5)

**Files:**
- Modify: `valis/non_rigid_registrars.py` (~1402 `reg_tile`, ~1479 `calc`), `valis/registration.py` (`measure_error` ~4388; new private `Valis._drop_stale_reference_field()`)
- Test: `tests/histo/test_tiles.py`, `tests/histo/test_measure_error.py`

- [ ] **Step 1 (fix 3 test):** `test_tiled_micro_he_against_grey`: the pair's tiled micro registration (as Task 2 step 3, RGB H&E moving, grey IF fixed) completes. Run; expect FAIL (axis error in the edge test on a 2-D fixed tile).
- [ ] **Step 2 (fix 3):** `if moving_tile.interpretation == "srgb" and fixed_tile.interpretation == "srgb":`. PASS. Commit `Tile edge test only when both tiles are RGB`.
- [ ] **Step 3 (fix 4 test):** `test_tile_exception_surfaces`: `reg = object.__new__(NonRigidTileRegistrar)`, `reg.n_tiles = 2`, `reg.reg_tile = lambda **_: (_ for _ in ()).throw(ValueError("boom"))`; `pytest.raises(ValueError, match="boom")` around `reg.calc()`. Expect FAIL (pqdm returns the exception; failure comes later in `stitch_tiles`).
- [ ] **Step 4 (fix 4):** add `exception_behaviour='immediate'` to the `pqdm` call. PASS. Commit `Tile registration: raise tile errors at once`.
- [ ] **Step 5 (fix 5 tests):** `test_measure_error_after_tiled_micro` (pair, tiled micro, then `registrar.measure_error()` returns a DataFrame) — expect FAIL (shape crash). `test_stale_field_refuses_nonzero`: a fake registrar (`types.SimpleNamespace` with `get_ref_slide`, `_full_displacement_shape_rc=(4, 4)`) whose reference has `stored_dxdy=False` and a nonzero `_bk_dxdy_np` of shape (2, 3, 3): `Valis._drop_stale_reference_field(fake)` raises `RuntimeError` matching "nonzero displacement field". A zero field of the wrong shape is dropped (`fwd_dxdy`, `bk_dxdy` None afterwards).
- [ ] **Step 6 (fix 5):** port `_drop_stale_reference_field` from Levente's file as a `Valis` method; first line of `measure_error` calls it. PASS. Commit `measure_error: drop the reference's stale zero field`.

### Task 4: Environment fixes (Levente 6, histo 9, 10)

**Files:**
- Modify: `valis/valtils.py` (`get_ncpus_available` ~219), `valis/registration.py` (`cleanup` ~4784), `valis/slide_io.py` (~275, new `_save_bf_formats(formats: list[str]) -> None`)
- Test: `tests/histo/test_environment.py`

- [ ] **Step 1 (fix 6 tests):** with monkeypatched env: `SLURM_CPUS_PER_TASK=3` → 3; `=1` → 2; unset → equals upstream's affinity count (≥ 2). Expect FAIL on the first.
- [ ] **Step 2 (fix 6):** SLURM value when set, else the existing logic; `max(2, ...)`. PASS. Commit `Use the CPUs SLURM gave the job`.
- [ ] **Step 3 (fix 9 test):** `test_rigid_only_register`: pair, `Valis(..., non_rigid_registrar_cls=None)`, `register()` → rigid registrar is not None and a point maps within 3 px of `xy + shift` (as histo's `check_image.py`). Expect FAIL (`None`).
- [ ] **Step 4 (fix 9):** in `cleanup`, set `non_rigid_reg_kwargs[NON_RIGID_REG_CLASS_KEY]` only if the attribute exists. PASS. Commit `Rigid-only registration: cleanup without non-rigid kwargs`.
- [ ] **Step 5 (fix 10 test):** monkeypatch `slide_io.BF_FORMAT_F` to a file in a `chmod 0o500` tmp dir; `slide_io._save_bf_formats(["tif"])` does not raise and emits a warning. Expect FAIL (no such function).
- [ ] **Step 6 (fix 10):** move the save block of `init_jvm` into `_save_bf_formats`, catching `OSError` (warning names the path). PASS. Commit `Read-only install: skip saving the Bio-Formats list`.

### Task 5: GPU fixes (7, 8)

**Files:**
- Modify: `valis/feature_detectors.py`, `valis/feature_matcher.py`, `valis/non_rigid_registrars.py`
- Test: `tests/histo/test_gpu_paths.py`

- [ ] **Step 1 (fix 7 test):** `test_no_numpy_from_device_tensor`: scan `valis/*.py` text; assert no `.detach().numpy()` remains (CPU CI cannot run CUDA; this guards the edit). Expect FAIL.
- [ ] **Step 2 (fix 7):** `gh pr diff 239 -R MathOnco/valis > /tmp/...; git apply --include='valis/*'` (applies clean to 1.2.0). PASS. Commit `GPU: move tensors to CPU before numpy (PR #239)` crediting `marcovarrone`, commit `bd97743`.
- [ ] **Step 3 (fix 8 test):** `test_lightglue_float64_inputs`: DISK features of the pair's two images (`DiskFD().detect_and_compute`), cast keypoints and descriptors to float64, `LightGlueMatcher(feature_detector=DiskFD()).match_images(...)` returns ≥ 1 match. Expect FAIL ("same dtype").
- [ ] **Step 4 (fix 8):** `.float()` on each `torch.from_numpy(...)` of keypoints/descriptors in `LightGlueMatcher` (`match_images`, `estimate_rotation_brute_force`; ~1333, 1350–1351, 1419–1420, 1451–1452). PASS. Commit `LightGlue: cast inputs to float32`, crediting the idea to nf-austin/valis (rewritten; it has no licence).

### Task 6: `valis/histo.py`

**Files:**
- Create: `valis/histo.py`, `tests/histo/test_histo_module.py`

**Interfaces:**
- Produces (same names and semantics as Levente's `valis_fixes.py@85a88e5` and `images.py`):
  - `given_rigid(px_to_um: dict[str, ndarray], size_px: dict[str, tuple[int, int]], fixed_um_to_other_um: ndarray, fixed: str, other: str) -> None`
  - `bilinear_points()` context manager
  - `hematoxylin(rgb: ndarray, glass) -> ndarray` (float32, ≥ 0)
  - `class Hematoxylin(preprocessing.HEDeconvolution)` with `process_image(self, glass, h_max, *args, **kwargs) -> ndarray` (float32, 0–255)

- [ ] **Step 1: tests.**
  - `test_hematoxylin_glass_is_zero`: pixels equal to `glass` → 0; a purple pixel `(120, 60, 160)` with glass `(240, 240, 240)` → > 0; dtype float32.
  - `test_hematoxylin_processor_on_glass_tile`: `Hematoxylin` on an all-glass RGB tile returns zeros, float32, no `LinAlgError`.
  - `test_bilinear_constant_and_ramp`: constant field (3, −2) moves points by (3, −2); a linear ramp field gives the exact bilinear value at a non-integer point; mismatched `displacement_shape_rc` raises `ValueError`.
  - `test_bilinear_restores_on_exception`: raise inside `with bilinear_points():`; afterwards `warp_tools.warp_xy_non_rigid` is the original function.
  - `test_given_rigid_reproduces_transform`: the pair, IF 512×512 and the H&E as a 512×497 crop (axes round differently); given a known similarity (rotation 7°, the shift), register rigid-only via `given_rigid`; mapped points within 1 px of truth on both axes.
  - `test_given_rigid_twice_does_not_compound`: call `given_rigid` twice, then register; same result as once.
  Expect FAIL (no module).
- [ ] **Step 2: implement.** Port the four from Levente's files. `given_rigid` wraps a module-level reference to the upstream `rigid_register_partial` captured at import, not the current attribute, so repeat calls replace rather than nest. No `install()`, no version guard. Module docstring: what each is for, one line each.
- [ ] **Step 3:** run `pytest tests/histo -q`; all PASS. Commit `valis.histo: given_rigid, bilinear_points, Hematoxylin` with Levente as co-author.

### Task 7: Offline image `docker/histo/`

**Files:**
- Create: `docker/histo/environment.yml`, `docker/histo/Dockerfile`, `docker/histo/check_image.py`, `.dockerignore`

**Interfaces:**
- Produces: `docker buildx build -f docker/histo/Dockerfile --build-arg TORCH=cpu|cu130 .` (context = repo root); `/opt/check_image.py` in the image; `ENV TORCH_HOME=/opt/torch JAVA_HOME=/opt/conda/lib/jvm PATH=/opt/conda/bin:$PATH`.

- [ ] **Step 1:** `environment.yml` = Levente's `envs/valis.yml@85a88e5` (conda part and pip part with the CPU extra index and `+cpu` torch), minus `valis-wsi` and `instanseg-torch`, plus `pytest==9.2.0`; header says where the pins came from and how to install VALIS from a tag outside the image.
- [ ] **Step 2:** `Dockerfile` from histo's `tools/containers/valis/Dockerfile`, changed: `ARG TORCH=cpu`; for CUDA one commented `sed` swaps `+cpu`/`whl/cpu` for `+${TORCH}`/`whl/${TORCH}` in the env file before `micromamba install -f`; `COPY` the checkout and `pip install .` (VALIS from this repo, not PyPI); Bio-Formats jar by the sha256 above; bake DISK + LightGlue (importing `valis.registration` builds them) and RAFT (`non_rigid_registrars.RAFTWarper()`); no DeDoDe/DINOv2. `.dockerignore` excludes `examples/`, `docs/`, `tests/`, `.git`. Verify the CUDA wheel exists first: `pip download --no-deps --index-url https://download.pytorch.org/whl/cu130 torch==2.14.1 -d /tmp/x` (stop and report if not).
- [ ] **Step 3:** `check_image.py` from histo's, minus `valis_fixes` and both workarounds (`non_rigid_reg_kwargs = {}` and the `BF_FORMAT_F` redirect: fixes 9 and 10 make them unnecessary, so the check now proves them). Prints versions and `torch.cuda.is_available()`; asserts the jar is on the JVM class path, no `~/.m2`/`~/.jgo`, rigid error < 3 px; prints `ok`.
- [ ] **Step 4:** build CPU (amd64, emulated on the Mac); run `docker run --rm --platform linux/amd64 --network none --read-only --tmpfs /tmp -e HOME=/tmp IMAGE python /opt/check_image.py` → `ok`; run `docker run --rm --platform linux/amd64 --network none -v "$PWD/tests:/work/tests:ro" -w /work IMAGE pytest tests/histo -q -p no:cacheprovider` → all pass. Expected size well under histo's 8.2 GB.
- [ ] **Step 5:** Commit `Offline histo image (CPU, CUDA)`.

### Task 8: CI, upstream workflows, README

**Files:**
- Create: `.github/workflows/histo-image.yml`, `README.histo.md`
- Delete: `.github/workflows/ci.yml`, `.github/workflows/doc_checks.yml`, `.github/workflows/python-publish.yml`
- Modify: `README.rst` (one line at the top pointing to `README.histo.md`)

- [ ] **Step 1:** `histo-image.yml`:
  - `pull_request` and `push` to `main`: build CPU image (buildx, GHA cache), run the two Task 7 step 4 commands. No push.
  - `push` tags `v1.2.*`: same test job, then a publish job (`needs: test`, `permissions: packages: write`) that first fails unless `${GITHUB_REF_NAME#v}` equals the version in `pyproject.toml`, then builds and pushes `ghcr.io/josenimo/valis:<N>` (CPU) and `:<N>-cuda`, and prints both digests. Free runner disk before the CUDA build if needed.
- [ ] **Step 2:** delete the three upstream workflows (their matrix runs upstream's network-bound example tests; PyPI publishing is not ours).
- [ ] **Step 3:** `README.histo.md` (short): purpose; the fix list (numbered as in the spec, one line each); `valis.histo`; versioning `1.2.N` and tags; images and how histo pins them by digest; pip install from a tag; upstream sync (`git fetch upstream`, merge a tag into a branch, PR into `main`, bump N); local dev env; note for histo and Levente's switch-over: drop `valis_fixes` imports and `install()`, import from `valis.histo`, and histo's `he_register.py` per-axis compensation for the old width-only `given_rigid` must go.
- [ ] **Step 4:** `actionlint .github/workflows/histo-image.yml` if available (else `python -c "import yaml,sys; yaml.safe_load(open(sys.argv[1]))"`); `pytest tests/histo -q` in the dev env passes.
- [ ] **Step 5:** Commit `CI: test and publish the histo image`, then `README.histo.md`.

## After the plan (user)

Push `feat/histo-fork`, open the PR into `main`, watch CI. After merge, tag `v1.2.1` and push the tag; set the GHCR packages `valis` to public (GHCR packages start private; the cluster cannot pull private ones). Then the histo switch-over is a separate plan on `feat/he-integration`.
