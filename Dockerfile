# syntax=docker/dockerfile:1
#
# One Dockerfile, several stages (like PyTorch's -devel / -runtime images):
#
#   base     Rust + uv + Python: the toolchains, no source
#   dev      base + build/test tools; mount your checkout and work inside
#   builder  builds the Python wheel (which contains the compiled Rust)
#   runtime  slim Python with the wheel installed: `import delta`, no Rust
#
#   docker build --target dev     -t delta:dev .
#   docker build --target runtime -t delta .
#
# Rust users don't need an image: depend on the crates with cargo.

ARG RUST_VERSION=1
ARG PYTHON_VERSION=3.12
# builder and runtime use the same Debian release, so the wheel's glibc
# requirement is met by the runtime image
ARG DEBIAN=trixie

# ---------------------------------------------------------------- base ----
FROM docker.io/library/rust:${RUST_VERSION}-slim-${DEBIAN} AS base
ARG PYTHON_VERSION

RUN apt-get update \
    && apt-get install -y --no-install-recommends make \
    && rm -rf /var/lib/apt/lists/*

# uv manages Python and the venv, as in local development
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

ENV UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_LINK_MODE=copy
# put it on PATH as python3: PyO3's build script looks for it there when
# `cargo build/test --workspace` compiles the bindings crate
RUN uv python install ${PYTHON_VERSION} \
    && ln -s "$(uv python find ${PYTHON_VERSION})" /usr/local/bin/python3 \
    && ln -s python3 /usr/local/bin/python

# ----------------------------------------------------------------- dev ----
# Toolchains only; the source comes from a bind mount:
#
#   docker run --rm -it -v "$PWD":/workspace \
#       -v delta-target:/opt/target -v delta-cargo:/usr/local/cargo/registry \
#       delta:dev
FROM base AS dev

RUN rustup component add clippy rustfmt

# Keep build output and the venv inside the container (or in the volumes
# above) so they don't collide with the ones in your checkout.
ENV CARGO_TARGET_DIR=/opt/target \
    UV_PROJECT_ENVIRONMENT=/opt/venv

WORKDIR /workspace
CMD ["bash"]

# ------------------------------------------------------------- builder ----
FROM base AS builder
ARG PYTHON_VERSION

RUN uv venv --python ${PYTHON_VERSION} /opt/build-venv \
    && uv pip install --python /opt/build-venv maturin

WORKDIR /src
COPY . .

# cache mounts keep the cargo registry and compiled deps between builds
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target \
    cd crates/delta-py \
    && /opt/build-venv/bin/maturin build --release \
        --interpreter /opt/build-venv/bin/python \
        --out /dist

# ------------------------------------------------------------- runtime ----
FROM docker.io/library/python:${PYTHON_VERSION}-slim-${DEBIAN} AS runtime

RUN --mount=type=bind,from=builder,source=/dist,target=/dist \
    pip install --no-cache-dir /dist/*.whl

# fail the build if the package does not import
RUN python -c "import delta, delta.nn, delta.optim; print('delta', delta.tensor([1.0]).shape)"

CMD ["python"]
