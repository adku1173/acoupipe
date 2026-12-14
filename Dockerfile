# AcouPipe image with the runtime dependencies pinned by uv.lock.
#
# The builder stage installs AcouPipe into a virtual environment with uv. The final
# stage only contains this environment and the app script on top of a slim Python
# image, without compilers, package caches or the source tree.

FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim AS builder

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0 \
    UV_PROJECT_ENVIRONMENT=/opt/venv

# git and a C compiler are required for dependencies locked from git repositories (e.g. traits)
RUN apt-get update && apt-get install -y --no-install-recommends git gcc libc6-dev && rm -rf /var/lib/apt/lists/*

WORKDIR /src

# install the locked dependencies first, so that this layer is reused if only the source changes
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project

COPY . .
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable


FROM python:3.13-slim-bookworm

# https://github.com/numba/numba/issues/4032: the Numba cache directory has to be
# writable for users without root privileges (docker run --user). These users also
# have no writable home directory, which is required by Ray.
ENV NUMBA_CACHE_DIR=/tmp/numba_cache \
    HOME=/tmp \
    PATH="/opt/venv/bin:$PATH"

COPY --from=builder /opt/venv /opt/venv
COPY --chmod=755 ./app /app

# run the main.py script to save data to file
CMD [ "python", "/app/main.py" ]
