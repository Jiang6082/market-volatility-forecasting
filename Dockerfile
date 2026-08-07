# CPU-only image for reproducing the market-volatility-forecasting pipeline.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# System build deps for scientific wheels (kept minimal).
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git \
    && rm -rf /var/lib/apt/lists/*

# Install dependencies first (better layer caching), then the package.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --upgrade pip \
    && pip install -e ".[data,dev,econometric]" \
    && pip install "torch>=2.1" --index-url https://download.pytorch.org/whl/cpu

COPY . .

# Default: run the test suite. Override to reproduce the full pipeline, e.g.:
#   docker run --rm <image> python scripts/reproduce.py --config configs/default.yaml
CMD ["pytest", "-q"]
