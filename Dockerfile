#
# Stage 1: Builder
#
FROM python:3.12-slim-trixie AS builder

# Update OS and Python/PIP Packages
# Install curl
RUN apt-get update && \
    apt-get upgrade -y && \
    apt-get install -y curl && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

RUN python -m pip install --upgrade pip

# Copy uv binary from the source image INTO the builder stage
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

WORKDIR /app

# Copy dependency files
COPY pyproject.toml uv.lock ./

# Install every extra except sqlite-vec and hnswlib, vector search for the
# SQLite vector stores of single-user setups. The gpu extra is installed only
# when GPU is true.
ARG GPU="false"
ARG SCM_VERSION="0.0.0"
ENV SETUPTOOLS_SCM_PRETEND_VERSION=${SCM_VERSION}

# Install dependencies into a virtual environment, but NOT the project itself
RUN --mount=type=cache,target=/root/.cache/uv \
    if [ "$GPU" = "true" ]; then \
        uv sync --frozen --package memmachine-server --no-install-workspace --no-editable --no-dev --all-extras --no-extra sqlite-vec --no-extra hnswlib; \
    else \
        uv sync --frozen --package memmachine-server --no-install-workspace --no-editable --no-dev --all-extras --no-extra gpu --no-extra sqlite-vec --no-extra hnswlib; \
    fi

# Copy the application source code
COPY . /app

# Install the project itself from the local source
RUN --mount=type=cache,target=/root/.cache/uv \
    if [ "$GPU" = "true" ]; then \
        uv sync --frozen --package memmachine-server --no-editable --no-dev --all-extras --no-extra sqlite-vec --no-extra hnswlib; \
    else \
        uv sync --frozen --package memmachine-server --no-editable --no-dev --all-extras --no-extra gpu --no-extra sqlite-vec --no-extra hnswlib; \
    fi

#
# Stage 2: Final
#
FROM python:3.12-slim-trixie AS final

# Update OS and Python/PIP Packages
# Install curl
RUN apt-get update && \
    apt-get upgrade -y && \
    apt-get install -y curl && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

RUN python -m pip install --upgrade pip

WORKDIR /app

# Copy the environment from the builder stage
COPY --from=builder /app/.venv /app/.venv

# Set the PATH to include the virtual environment's bin directory
ENV PATH="/app/.venv/bin:$PATH"

# Download NLTK data and models
RUN python -c "import nltk, sys; \
    passed = nltk.download('punkt_tab') and nltk.download('stopwords'); \
    sys.exit(0 if passed else 1)"

# Set host to 0.0.0.0 to allow external access
ENV HOST=0.0.0.0

EXPOSE 8080
CMD ["sh", "-c", "memmachine-server"]
