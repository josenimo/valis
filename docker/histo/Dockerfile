# VALIS from this checkout with the pins of docker/histo/environment.yml; no network at run time.
# Build from the repo root: docker buildx build -f docker/histo/Dockerfile --build-arg TORCH=cpu|cu130 .
FROM mambaorg/micromamba:2.10.0

USER root

ARG TORCH=cpu

# Apptainer and Nextflow skip the micromamba entrypoint, so nothing activates the env.
ENV PATH=/opt/conda/bin:$PATH \
    JAVA_HOME=/opt/conda/lib/jvm \
    TORCH_HOME=/opt/torch \
    PYTHONDONTWRITEBYTECODE=1

COPY docker/histo/environment.yml /tmp/environment.yml
# CUDA builds swap the CPU torch wheels and index for ${TORCH} ones (no-op for cpu).
# micromamba keeps pip's cache and, despite clean -a, its extracted packages: ~1 GB left in the layer.
RUN sed -i "s/+cpu/+${TORCH}/g; s#whl/cpu#whl/${TORCH}#g" /tmp/environment.yml \
    && PIP_NO_CACHE_DIR=1 micromamba install -y -n base -f /tmp/environment.yml \
    && micromamba clean -a -y \
    && rm -rf /tmp/environment.yml /opt/conda/pkgs

# init_jvm uses a jar next to slide_io.py, else fetches Bio-Formats from Maven. Before VALIS: source edits reuse it.
ADD --checksum=sha256:c6e60665d53a334b66e4d635340151f403dfe57a64704c573dd4c03b873befb9 --chmod=644 \
    https://downloads.openmicroscopy.org/bio-formats/8.5.0/artifacts/bioformats_package.jar \
    /opt/conda/lib/python3.11/site-packages/valis/bioformats_package.jar

# Bind mount, not COPY: the source does not stay in a layer.
# ADD --chmod made valis/ 644 too; without x, non-root users (Apptainer) cannot import it.
RUN --mount=type=bind,source=.,target=/src,rw pip install --no-cache-dir /src \
    && chmod 755 /opt/conda/lib/python3.11/site-packages/valis

# Importing valis.registration builds DISK + LightGlue and RAFTWarper loads RAFT; both download weights, so bake them.
# Lock files record what was installed, for diffing two images.
RUN python -c "from valis import registration, non_rigid_registrars; non_rigid_registrars.RAFTWarper()" \
    && test -x "$JAVA_HOME/bin/java" \
    && pip freeze > /opt/pip-freeze.txt \
    && micromamba env export -n base --explicit > /opt/conda-explicit.txt

COPY docker/histo/check_image.py /opt/
